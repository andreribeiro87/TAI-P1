//! Mamba-3 SSM — inference only. Loads weights, runs forward via burn tensors.
//!
//! No Module trait, no Config, no autodiff. Just tensors and math.

use std::ops::Range;

use arithmetic_coding::Model;
use burn::backend::NdArray;
use burn::prelude::*;
use burn::tensor::activation::{sigmoid, softplus};

use super::{ALPHABET_SIZE, MAX_DENOM};

type B = NdArray<f32>;
type Dev = <B as Backend>::Device;

const D: usize = 128; // d_model
const DS: usize = 16; // d_state
const DC: usize = 4; // d_conv
const DI: usize = 256; // d_inner
const HD: usize = 64; // head_dim
const NH: usize = 4; // n_heads
const VS: usize = 256; // vocab_size

// ── Weight structs (plain data, no derive) ───────────────────────────────────

struct BlockW {
    norm_w: Tensor<B, 1>,
    norm_b: Tensor<B, 1>,
    in_proj: Tensor<B, 2>,
    conv_w: Tensor<B, 3>,
    conv_b: Tensor<B, 1>,
    alpha_log: Tensor<B, 1>,
    gamma_log: Tensor<B, 1>,
    b_w: Tensor<B, 2>,
    b_b: Tensor<B, 1>,
    c_w: Tensor<B, 2>,
    c_b: Tensor<B, 1>,
    bn_w: Tensor<B, 1>,
    bn_b: Tensor<B, 1>,
    gate: Tensor<B, 2>,
    out: Tensor<B, 2>,
    d: Tensor<B, 2>,
}

struct SwiGLUW {
    norm_w: Tensor<B, 1>,
    norm_b: Tensor<B, 1>,
    gate: Tensor<B, 2>,
    up: Tensor<B, 2>,
    down: Tensor<B, 2>,
}

struct W {
    emb: Tensor<B, 2>,
    blocks: [BlockW; 2],
    swiglus: [SwiGLUW; 2],
    fn_w: Tensor<B, 1>,
    fn_b: Tensor<B, 1>,
    head: Tensor<B, 2>,
}

// ── Load helpers ─────────────────────────────────────────────────────────────

fn f(p: &str) -> Vec<f32> {
    std::fs::read(p)
        .unwrap_or_else(|e| panic!("{p}: {e}"))
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}
fn t1(d: &[f32], dev: &Dev) -> Tensor<B, 1> {
    Tensor::from_floats(d, dev)
}
fn t2(d: &[f32], r: usize, c: usize, dev: &Dev) -> Tensor<B, 2> {
    Tensor::from_floats(burn::tensor::TensorData::new(d.to_vec(), [r, c]), dev)
}

fn load_block(dir: &str, i: usize, dev: &Dev) -> BlockW {
    let p = format!("{dir}/mamba3_layers_{i}");
    let l = |s: &str| f(&format!("{p}_{s}.bin"));
    BlockW {
        norm_w: t1(&l("norm_weight"), dev),
        norm_b: t1(&l("norm_bias"), dev),
        in_proj: t2(&l("in_proj_weight"), DI * 3, D, dev),
        conv_w: {
            let d = l("conv1d_weight");
            Tensor::from_floats(burn::tensor::TensorData::new(d, [DI, 1, DC]), dev)
        },
        conv_b: t1(&l("conv1d_bias"), dev),
        alpha_log: t1(&l("alpha_log_log"), dev),
        gamma_log: t1(&l("gamma_log_log"), dev),
        b_w: t2(&l("B_proj_weight"), NH * DS, DI, dev),
        b_b: t1(&l("B_proj_bias"), dev),
        c_w: t2(&l("C_proj_weight"), NH * DS, DI, dev),
        c_b: t1(&l("C_proj_bias"), dev),
        bn_w: t1(&l("bc_norm_weight"), dev),
        bn_b: t1(&l("bc_norm_bias"), dev),
        gate: t2(&l("gate_proj_weight"), DI, DI, dev),
        out: t2(&l("out_proj_weight"), D, DI, dev),
        d: t2(&l("D"), NH, HD, dev),
    }
}

fn load_swiglu(dir: &str, i: usize, dev: &Dev) -> SwiGLUW {
    let p = format!("{dir}/mamba3_layers_{i}");
    let l = |s: &str| f(&format!("{p}_{s}.bin"));
    let h = (D * 8 / 3 + 255) / 256 * 256;
    SwiGLUW {
        norm_w: t1(&l("norm_weight"), dev),
        norm_b: t1(&l("norm_bias"), dev),
        gate: t2(&l("gate_proj_weight"), h, D, dev),
        up: t2(&l("up_proj_weight"), h, D, dev),
        down: t2(&l("down_proj_weight"), D, h, dev),
    }
}

fn load_all(dir: &str, dev: &Dev) -> W {
    let l = |s: &str| f(&format!("{dir}/{s}.bin"));
    W {
        emb: t2(&l("mamba3_embedding_weight"), VS, D, dev),
        blocks: [load_block(dir, 0, dev), load_block(dir, 2, dev)],
        swiglus: [load_swiglu(dir, 1, dev), load_swiglu(dir, 3, dev)],
        fn_w: t1(&l("mamba3_norm_f_weight"), dev),
        fn_b: t1(&l("mamba3_norm_f_bias"), dev),
        head: t2(&l("mamba3_lm_head_weight"), VS, D, dev),
    }
}

// ── Ops ──────────────────────────────────────────────────────────────────────

fn ln(x: Tensor<B, 2>, w: &Tensor<B, 1>, b: &Tensor<B, 1>) -> Tensor<B, 2> {
    let mu = x.clone().mean_dim(1);
    let xc = x.clone() - mu;
    let v = (xc.clone() * xc.clone()).mean_dim(1);
    xc / (v + 1e-5).sqrt() * w.clone().unsqueeze_dim(0) + b.clone().unsqueeze_dim(0)
}

fn conv_step(
    u: &Tensor<B, 2>,
    w: &Tensor<B, 3>,
    bias: &Tensor<B, 1>,
    buf: &mut Tensor<B, 2>,
) -> Tensor<B, 2> {
    let b = u.shape().dims[0];
    let wd = w.to_data();
    let bd = buf.to_data();
    let ud = u.to_data();
    let sd = bias.to_data();
    let wf: &[f32] = wd.as_slice::<f32>().unwrap();
    let bf: &[f32] = bd.as_slice::<f32>().unwrap();
    let uf: &[f32] = ud.as_slice::<f32>().unwrap();
    let bs: &[f32] = sd.as_slice::<f32>().unwrap();
    let mut out = vec![0.0f32; b * DI];
    let mut nb = vec![0.0f32; b * DI * (DC - 1)];
    for bi in 0..b {
        for c in 0..DI {
            let w0 = c * DC;
            let bb = bi * DI * (DC - 1) + c * (DC - 1);
            let ui = bi * DI + c;
            out[ui] = bs[c]
                + wf[w0] * bf[bb]
                + wf[w0 + 1] * bf[bb + 1]
                + wf[w0 + 2] * bf[bb + 2]
                + wf[w0 + 3] * uf[ui];
            nb[bb] = bf[bb + 1];
            nb[bb + 1] = bf[bb + 2];
            nb[bb + 2] = uf[ui];
        }
    }
    *buf = Tensor::from_floats(
        burn::tensor::TensorData::new(nb, [b, DI * (DC - 1)]),
        &u.device(),
    );
    Tensor::from_floats(burn::tensor::TensorData::new(out, [b, DI]), &u.device())
}

fn mamba_step(
    x: Tensor<B, 2>,
    w: &BlockW,
    st: &mut Tensor<B, 4>,
    buf: &mut Tensor<B, 2>,
) -> Tensor<B, 2> {
    let res = x.clone();
    let xn = ln(x, &w.norm_w, &w.norm_b);
    let p = xn.matmul(w.in_proj.clone().transpose());
    let ch = p.chunk(3, 1);
    let u = ch[0].clone();
    let g_raw = ch[2].clone();

    let uc = conv_step(&u, &w.conv_w, &w.conv_b, buf);
    let uc = sigmoid(uc.clone()) * uc;

    let a = sigmoid(w.alpha_log.clone().exp()).reshape([1, NH, 1, 1]);
    let gm = softplus(w.gamma_log.clone().exp(), 1.0).reshape([1, NH, 1, 1]);

    let br = uc.clone().matmul(w.b_w.clone().transpose()) + w.b_b.clone().unsqueeze_dim(0);
    let cr = uc.clone().matmul(w.c_w.clone().transpose()) + w.c_b.clone().unsqueeze_dim(0);
    // bc_norm per head: reshape to [B*NH, DS], apply ln, reshape back
    let b = ln(br.reshape([-1, DS as i32]), &w.bn_w, &w.bn_b).reshape([-1, NH as i32, DS as i32]);
    let c = ln(cr.reshape([-1, DS as i32]), &w.bn_w, &w.bn_b).reshape([-1, NH as i32, DS as i32]);
    let uh = uc.reshape([-1, NH as i32, HD as i32]);

    *st = a.clone() * st.clone() + gm * (b.unsqueeze_dim(3) * uh.clone().unsqueeze_dim(2));
    let y = (c.unsqueeze_dim(3) * st.clone()).sum_dim(2); // [B, NH, 1, HD]
    let y = y.reshape([-1, NH as i32, HD as i32]); // [B, NH, HD]
    let y = y + uh * w.d.clone().unsqueeze_dim(0);
    // Gate: y = sigmoid(gate_proj(g_raw)) * y
    let gate = sigmoid(g_raw.matmul(w.gate.clone().transpose()));
    let y = gate * y.reshape([-1, DI as i32]);
    // out_proj: y @ W^T → [B, D]
    y.matmul(w.out.clone().transpose()) + res
}

fn swiglu(x: Tensor<B, 2>, w: &SwiGLUW) -> Tensor<B, 2> {
    let residual = x.clone();
    let xn = ln(x, &w.norm_w, &w.norm_b);
    let g = {
        let g_raw = xn.clone().matmul(w.gate.clone().transpose());
        g_raw.clone() * sigmoid(g_raw)
    };
    let u = xn.matmul(w.up.clone().transpose());
    (g * u).matmul(w.down.clone().transpose()) + residual
}

fn fwd(byte: u8, w: &W, st: &mut [Tensor<B, 4>; 2], bf: &mut [Tensor<B, 2>; 2]) -> Tensor<B, 1> {
    let dev = &w.emb.device();
    let idx = Tensor::<B, 1, burn::tensor::Int>::from_data([byte as i32], dev);
    let x = w.emb.clone().select(0, idx);
    let x = mamba_step(x, &w.blocks[0], &mut st[0], &mut bf[0]);
    let x = swiglu(x, &w.swiglus[0]);
    let x = mamba_step(x, &w.blocks[1], &mut st[1], &mut bf[1]);
    let x = swiglu(x, &w.swiglus[1]);
    let x = ln(x, &w.fn_w, &w.fn_b);
    x.matmul(w.head.clone().transpose()).reshape([VS as i32])
}

// ── Arithmetic coding wrapper ────────────────────────────────────────────────

pub struct Mamba3Model {
    w: W,
    st: [Tensor<B, 4>; 2],
    bf: [Tensor<B, 2>; 2],
    prev: u8,
    cumul: Vec<u32>,
    ns: usize,
    b2s: [u16; ALPHABET_SIZE],
    s2b: Vec<u8>,
}

impl Mamba3Model {
    pub fn from_dir(dir: &str, active: &[bool; ALPHABET_SIZE]) -> Self {
        let dev = Dev::default();
        let w = load_all(dir, &dev);
        let st = [
            Tensor::zeros([1, NH, DS, HD], &dev),
            Tensor::zeros([1, NH, DS, HD], &dev),
        ];
        let bf = [
            Tensor::zeros([1, DI * (DC - 1)], &dev),
            Tensor::zeros([1, DI * (DC - 1)], &dev),
        ];
        let mut b2s = [u16::MAX; 256];
        let mut s2b = Vec::new();
        for (b, &on) in active.iter().enumerate() {
            if on {
                b2s[b] = s2b.len() as u16;
                s2b.push(b as u8);
            }
        }
        let ns = s2b.len() + 1;
        let mut m = Self {
            w,
            st,
            bf,
            prev: 0,
            cumul: vec![0; ns + 1],
            ns,
            b2s,
            s2b,
        };
        m.build();
        m
    }

    fn build(&mut self) {
        let lg = fwd(self.prev, &self.w, &mut self.st, &mut self.bf);
        let ld = lg.to_data();
        let lf: &[f32] = ld.as_slice::<f32>().unwrap();
        let mx = lf.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut p = vec![0.0f32; self.ns];
        let mut s = 0.0;
        for i in 0..self.ns - 1 {
            p[i] = (lf[self.s2b[i] as usize] - mx).exp();
            s += p[i];
        }
        p[self.ns - 1] = s / self.ns as f32;
        let inv = 1.0 / s;
        for i in 0..self.ns {
            p[i] *= inv;
            p[i] = p[i] * 0.995 + 0.005 / self.ns as f32;
        }
        let bud = (MAX_DENOM - self.ns as u32) as f32;
        self.cumul[0] = 0;
        for i in 0..self.ns {
            self.cumul[i + 1] = self.cumul[i] + 1 + (p[i] * bud) as u32;
        }
        let mut e = self.cumul[self.ns].saturating_sub(MAX_DENOM);
        if e > 0 {
            for i in (0..self.ns).rev() {
                if e == 0 {
                    break;
                }
                let c = self.cumul[i + 1] - self.cumul[i];
                if c > 1 {
                    let t = e.min(c - 1);
                    for k in i + 1..=self.ns {
                        self.cumul[k] -= t;
                    }
                    e -= t;
                }
            }
        }
    }

    fn step(&mut self, sym: Option<&u8>) {
        self.prev = sym.copied().unwrap_or(0);
        self.build();
    }
}

impl Model for Mamba3Model {
    type B = u32;
    type Symbol = u8;
    type ValueError = std::convert::Infallible;
    fn probability(&self, s: Option<&u8>) -> Result<Range<u32>, Self::ValueError> {
        let sl = match s {
            None => self.ns - 1,
            Some(&b) => self.b2s[b as usize] as usize,
        };
        Ok(self.cumul[sl]..self.cumul[sl + 1])
    }
    fn symbol(&self, v: u32) -> Option<u8> {
        let i = self.cumul.partition_point(|&c| c <= v).saturating_sub(1);
        if i < self.ns - 1 {
            Some(self.s2b[i])
        } else {
            None
        }
    }
    fn max_denominator(&self) -> u32 {
        MAX_DENOM
    }
    fn denominator(&self) -> u32 {
        self.cumul[self.ns]
    }
    fn update(&mut self, s: Option<&u8>) {
        self.step(s);
    }
}

impl super::CompressModel for Mamba3Model {
    const HAS_FREQ_TABLE: bool = false;
    fn build_for_compress(_: &[u8]) -> (Self, Option<[u32; ALPHABET_SIZE]>) {
        let d = std::env::var("MAMBA3_WEIGHTS_DIR").unwrap_or_else(|_| "weights/bin".into());
        (Self::from_dir(&d, &[true; 256]), None)
    }
    fn build_from_header(_: Option<&[u32; ALPHABET_SIZE]>) -> Self {
        let d = std::env::var("MAMBA3_WEIGHTS_DIR").unwrap_or_else(|_| "weights/bin".into());
        Self::from_dir(&d, &[true; 256])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_loads_and_predicts() {
        let d = "weights/bin";
        if !std::path::Path::new(&format!("{d}/mamba3_embedding_weight.bin")).exists() {
            return;
        }
        let m = Mamba3Model::from_dir(d, &[true; 256]);
        assert_eq!(m.ns, 257);
        assert!(m.cumul[256] <= MAX_DENOM && m.cumul[256] > 0);
        for s in 0..256u16 {
            let r = m.probability(Some(&(s as u8))).unwrap();
            assert!(r.end > r.start, "slot {s} zero");
        }
    }
}

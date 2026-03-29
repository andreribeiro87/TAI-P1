pub type U2 = u32;

#[derive(Debug, Clone, Copy)]
pub struct LCG {
    pub name: &'static str,
    value: u32,
    modulus: u32,
    increment: u32,
    multiplier: u32,
    postprocess: fn(u32) -> u32,
}

impl LCG {
    pub fn new(
        name: &'static str,
        modulus: u32,
        multiplier: u32,
        increment: u32,
        seed: u32,
        postprocess: Option<fn(u32) -> u32>,
    ) -> LCG {
        LCG {
            value: seed,
            modulus,
            increment,
            multiplier,
            name,
            postprocess: postprocess.unwrap_or(|x| x),
        }
    }
}

impl Iterator for LCG {
    type Item = U2;

    fn next(&mut self) -> Option<Self::Item> {
        self.value =
            (self.postprocess)(((self.multiplier) * (self.value) + self.increment) % self.modulus);
        Some(self.value as U2)
    }
}

pub fn pack_u2(values: impl IntoIterator<Item = U2>) -> Vec<u8> {
    let mut out = Vec::new();
    let mut buf = 0u8;
    let mut n = 0u32;
    for v in values {
        let v = ((v >> 29) & 3) as u8;
        buf |= v << (2 * n);
        n += 1;
        if n == 4 {
            out.push(buf);
            buf = 0;
            n = 0;
        }
    }
    if n > 0 {
        out.push(buf);
    }
    out
}

pub fn create_lcg_with_seed(seed: u32) -> [LCG; 5] {
    [
        LCG::new(
            "ZX81 / ZX Spectrum",
            (1 << 16) + 1,
            75,
            0,
            seed,
            Some(|x| (x - 1) / (1 << 16)),
        ),
        LCG::new(
            "Borland C/C++",
            1 << 31,
            22695477,
            1,
            seed,
            Some(|x| x << 2 >> 18),
        ),
        LCG::new(
            "glibc / GCC",
            1 << 31,
            1103515245,
            12345,
            seed,
            Some(|x| x << 2),
        ),
        LCG::new(
            "ANSI C (C90/C99/C11)",
            1 << 31,
            1103515245,
            12345,
            seed,
            None, // Some(|x| x << 2 >> 18),
        ),
        LCG::new(
            "MS Visual C/C++",
            1 << 31,
            214013,
            2531011,
            seed,
            Some(|x| x << 2 >> 18),
        ),
    ]
}

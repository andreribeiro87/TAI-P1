pub mod bwt;

pub trait Transformation: Send + Sync {
    fn transform(&self, data: &[u8]) -> (Option<Vec<u8>>, Vec<u8>);
    fn inverse(&self, data: Vec<u8>, extra: &[u8]) -> Vec<u8>;
    fn extra_data_size(&self) -> usize;
}

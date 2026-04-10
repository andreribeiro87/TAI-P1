from enum import IntEnum

class PyTransformKind(IntEnum):
    BwtM03 = 0
    Mtf = 1
    Rle = 2
    DeltaFirstOrder = 3
    DeltaSecondOrder = 4
    DeltaXor = 5
    Repair = 6
    Wfc = 7
    ColorYCoCg = 8
    RowPredictor = 9
    BytePlane = 10
    StereoMidSide = 11
    Wavelet53 = 12
    ImageNativeStill = 13
    BcjX86 = 14

class PyBlockType(IntEnum):
    Text = 0
    Binary = 1
    Mixed = 2
    Numerical = 3
    Repetitive = 4

class PyModelKind(IntEnum):
    Order0 = 0
    Order1 = 1
    Order2 = 2
    Order3 = 3
    Order0Adaptive = 4
    PpmLite = 5
    PpmZ = 6
    FenwickOrder0 = 7
    FenwickOrder1 = 8
    FenwickOrder2 = 9
    PpmD = 10
    PpmStar = 11
    Lz77 = 12
    Lz78 = 13
    CMix = 15
    FxCmix = 16
    GlibcRandByte = 18

class TransformResult:
    data: bytes
    metadata: bytes
    kind: PyTransformKind
    def data_size(self) -> int: ...
    def metadata_size(self) -> int: ...

class TransformChainResult:
    data: bytes
    transform_kinds: list[PyTransformKind]
    metadata_sizes: list[int]
    def data_size(self) -> int: ...
    def num_transforms(self) -> int: ...

class BlockFeatureSummary:
    entropy: float
    histogram_variance: float
    run_density: float
    zero_density: float
    bwt_benefit_estimate: float
    text_ratio: float
    repetition_ratio: float
    block_type: PyBlockType

class TransformChainProfile:
    transform_kinds: list[PyTransformKind]
    original_size: int
    transformed_size: int
    metadata_size: int
    original_entropy: float
    transformed_entropy: float
    original_run_density: float
    transformed_run_density: float
    original_zero_density: float
    transformed_zero_density: float
    original_histogram_variance: float
    transformed_histogram_variance: float
    roundtrip_ok: bool
    error: str | None
    def size_ratio(self) -> float: ...
    def total_size(self) -> int: ...
    def entropy_delta(self) -> float: ...

class ModelEvaluationResult:
    model_kind: PyModelKind
    transform_kinds: list[PyTransformKind]
    original_size: int
    compressed_size: int
    ratio: float
    bits_per_byte: float
    compression_time_ms: float
    decompression_time_ms: float
    lossless: bool
    error: str | None
    def total_time_ms(self) -> float: ...

class TransformPipeline:
    def __init__(self, kinds: list[PyTransformKind] | None = None) -> None: ...
    def transform(self, data: bytes) -> TransformChainResult: ...

def select_transform_chain(data: bytes) -> TransformChainResult: ...
def apply_transforms(data: bytes, kinds: list[PyTransformKind]) -> TransformChainResult: ...
def apply_single_transform(data: bytes, kind: PyTransformKind) -> TransformResult: ...
def inverse_transform(data: bytes, kind: PyTransformKind, metadata: bytes) -> bytes: ...

# Convenience wrappers
def bwt_transform(data: bytes) -> TransformResult: ...
def bcj_x86_transform(data: bytes) -> TransformResult: ...
def mtf_transform(data: bytes) -> TransformResult: ...
def wfc_transform(data: bytes) -> TransformResult: ...
def rle_transform(data: bytes) -> TransformResult: ...
def delta_first_order_transform(data: bytes) -> TransformResult: ...
def delta_second_order_transform(data: bytes) -> TransformResult: ...
def delta_xor_transform(data: bytes) -> TransformResult: ...
def repair_transform(data: bytes) -> TransformResult: ...
def color_ycocg_transform(data: bytes) -> TransformResult: ...
def row_predictor_transform(data: bytes) -> TransformResult: ...
def byte_plane_transform(data: bytes) -> TransformResult: ...
def stereo_mid_side_transform(data: bytes) -> TransformResult: ...
def wavelet53_transform(data: bytes) -> TransformResult: ...
def compute_block_features(data: bytes) -> BlockFeatureSummary: ...
def compute_mlp_features(data: bytes) -> list[float]: ...
def profile_transform_chain(
    data: bytes,
    kinds: list[PyTransformKind],
    verify_roundtrip: bool = True,
) -> TransformChainProfile: ...
def evaluate_model(
    data: bytes,
    model_kind: PyModelKind,
    transform_kinds: list[PyTransformKind] | None = None,
    verify_roundtrip: bool = True,
) -> ModelEvaluationResult: ...
def evaluate_models(
    data: bytes,
    model_kinds: list[PyModelKind],
    transform_kinds: list[PyTransformKind] | None = None,
    verify_roundtrip: bool = True,
) -> list[ModelEvaluationResult]: ...

# Metric functions
def compute_entropy(data: bytes) -> float: ...
def compute_run_density(data: bytes) -> float: ...
def compute_zero_density(data: bytes) -> float: ...
def compute_text_ratio(data: bytes) -> float: ...
def compute_histogram_variance(data: bytes) -> float: ...

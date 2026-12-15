import lightning as L
import torch


class MRIRuntime(L.Callback):
    """Process-level torch flags the MRI recipes depend on.

    Stage 1 (bf16) runs with TF32 matmuls; stage 2 (fp32) keeps matmuls in full fp32.
    """

    def __init__(self, num_threads=4, allow_tf32_matmul=True, allow_tf32_cudnn=True, cudnn_benchmark=True):
        self.num_threads = num_threads
        self.allow_tf32_matmul = allow_tf32_matmul
        self.allow_tf32_cudnn = allow_tf32_cudnn
        self.cudnn_benchmark = cudnn_benchmark

    def setup(self, trainer, pl_module, stage):
        torch.set_num_threads(self.num_threads)
        torch.backends.cuda.matmul.allow_tf32 = self.allow_tf32_matmul
        torch.backends.cudnn.allow_tf32 = self.allow_tf32_cudnn
        torch.backends.cudnn.benchmark = self.cudnn_benchmark

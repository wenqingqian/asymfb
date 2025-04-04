import torch
import fused_weight_gradient_mlp_cuda
from torch.profiler import profile, record_function, ProfilerActivity
import re
import os
import argparse
import contextlib
import torch.nn.functional as F

class TransposeProfiler:
    def __init__(self, test_only, p_any, batch, seq_len, hidden_size, tp_size, vocab_size = 50688, dtype=torch.float16):
        self.to = test_only
        self.p_any = p_any
        self.b = batch
        self.h = hidden_size
        self.t = tp_size
        self.s = seq_len
        self.vocab = vocab_size
        assert torch.cuda.is_available(), "cuda not available"
        assert hidden_size % tp_size == 0, "hidden size % tp size != 0"
        self.device = torch.device("cuda")
        self.dtype  = dtype
        self.pattern = re.compile(r'^C[A-Za-z]+_A[A-Za-z]+_B.*')
        self.profile()

    def profile(self):

        # QKV
        qkv_f,qkv_f_t,qkv_b1,qkv_b1t,qkv_b2,qkv_b2t = \
            self._profile(self.b*self.s, int(3*self.h/self.t), self.h)
        
        qkv_all   = qkv_f   + qkv_b1  + qkv_b2
        qkv_all_t = qkv_f_t + qkv_b1t + qkv_b2t

        diff_qkv = qkv_f_t - qkv_f - (qkv_all - qkv_all_t)
        if diff_qkv > 0 and (not self.to or self.p_any):
            print(f"[wqq]:QKV:{diff_qkv}")

        # dense
        dense_f,dense_f_t,dense_b1,dense_b1t,dense_b2,dense_b2t = \
            self._profile(self.b*self.s, self.h, int(self.h/self.t))

        dense_all   = dense_f   + dense_b1  + dense_b2
        dense_all_t = dense_f_t + dense_b1t + dense_b2t
      
        diff_dense = dense_f_t - dense_f - (dense_all - dense_all_t)
        if diff_dense > 0 and (not self.to or self.p_any):
            print(f"[wqq]:dense:{diff_dense}")

        # MLP
        mlp1_f,mlp1_f_t,mlp1_b1,mlp1_b1t,mlp1_b2,mlp1_b2t = \
            self._profile(self.b*self.s, int(4*self.h/self.t), self.h)

        mlp1_all   = mlp1_f   + mlp1_b1  + mlp1_b2
        mlp1_all_t = mlp1_f_t + mlp1_b1t + mlp1_b2t
        
        diff_mlp1 = mlp1_f_t - mlp1_f - (mlp1_all - mlp1_all_t)
        if diff_mlp1 > 0 and (not self.to or self.p_any):
            print(f"[wqq]:mlp1:{diff_mlp1}")

        mlp2_f,mlp2_f_t,mlp2_b1,mlp2_b1t,mlp2_b2,mlp2_b2t = \
            self._profile(self.b*self.s, self.h, int(4*self.h/self.t))

        mlp2_all   = mlp2_f   + mlp2_b1  + mlp2_b2
        mlp2_all_t = mlp2_f_t + mlp2_b1t + mlp2_b2t
        diff_mlp2 = mlp2_f_t - mlp2_f - (mlp2_all - mlp2_all_t)
        if diff_mlp2 > 0 and (not self.to or self.p_any):
            print(f"[wqq]:mlp2:{diff_mlp2}")

        # lm_logits
        llt_f,llt_f_t,llt_b1,llt_b1t,llt_b2,llt_b2t = \
            self._profile(self.b*self.s, int(self.vocab/self.t), self.h)

        llt_all   = llt_f   + llt_b1  + llt_b2
        llt_all_t = llt_f_t + llt_b1t + llt_b2t
        diff_llt = llt_all_t - llt_all

        if diff_llt > 0 and (not self.to or self.p_any):
            print(f"[wqq]:llt:{diff_llt}")

        # test_only
        if not self.to: return

        origin_sum = 0
        best_sum = 0
        if diff_qkv > 0:
            best_sum += qkv_all + qkv_f
        else:
            best_sum += qkv_all_t + qkv_f_t
        origin_sum += qkv_all_t + qkv_f_t
        if diff_dense > 0:
            best_sum += dense_all + dense_f
        else:
            best_sum += dense_all_t + dense_f_t
        origin_sum += dense_all_t + dense_f_t
        if diff_mlp1 > 0:
            best_sum += mlp1_all + mlp1_f
        else:
            best_sum += mlp1_all_t + mlp1_f_t
        origin_sum += mlp1_all_t + mlp1_f_t
        if diff_mlp2 > 0:
            best_sum += mlp2_all + mlp2_f
        else:
            best_sum += mlp2_all_t + mlp2_f_t
        origin_sum += mlp2_all_t + mlp2_f_t
        if diff_llt > 0:
            best_sum += llt_all + llt_f
        else:
            best_sum += llt_all_t + llt_f_t
        origin_sum += llt_all_t + llt_f_t
        print(f"[wqq]: batch: {self.b}, seq_length: {self.s}, tpsize: {self.t}, res: {(100-best_sum*100/origin_sum):.1f}%")

    def _profile(self, M, N, K, P=False):
        f , ft  = self.profile_forward  (M,N,K,P)
        b1, b1t = self.profile_backward1(M,N,K,P)
        b2, b2t = self.profile_backward2(M,N,K,P)
        return f,ft,b1,b1t,b2,b2t

    def warm_up(self):
        a = torch.randn(1024,1024,device=self.device,dtype=self.dtype)
        b = torch.randn(1024,1024,device=self.device,dtype=self.dtype)
        for _ in range(100):
            c = torch.matmul(a,b)

    def _profile_embedding(self):
        l = torch.randint(low=0, high=100, size=(self.b, self.s), device=self.device, dtype=torch.int64)
        rt = torch.randn(int(self.vocab/self.t), self.h, device=self.device, dtype=self.dtype) 
        r  = torch.randn(self.h, int(self.vocab/self.t), device=self.device, dtype=self.dtype) 
        with profile(activities=[ProfilerActivity.CUDA], record_shapes=True) as prof:
            for _ in range(30):
                C = F.embedding(l, r.t(), None, None, 2., False, False)
            
        events = prof.key_averages()
        time, time_t = None, None
        for event in events:
            if self.pattern.match(event.key):
                if event.count == 30:
                    time = event.cuda_time_total / event.count
                elif event.count == 31:
                    time_t = event.cuda_time_total / event.count
        print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=10))

    def profile_forward(self, M, N, K, P):

        l  = torch.randn(M, K, device=self.device, dtype=self.dtype) 
        r  = torch.randn(N, K, device=self.device, dtype=self.dtype) 
        rt = torch.randn(K, N, device=self.device, dtype=self.dtype) 
        with profile(activities=[ProfilerActivity.CUDA], record_shapes=True) as prof:
            for _ in range(30):
                C1 = torch.matmul(l, rt)
            for _ in range(31):
                C2 = torch.matmul(l, r.t())
            
        events = prof.key_averages()
        time, time_t = None, None
        for event in events:
            if self.pattern.match(event.key):
                if event.count == 30:
                    time = event.cuda_time_total / event.count
                elif event.count == 31:
                    time_t = event.cuda_time_total / event.count
        if time is None:
            def _profile_forward_1():
                with profile(activities=[ProfilerActivity.CUDA], record_shapes=True) as _prof:
                    for _ in range(30):
                        _C = torch.matmul(l, rt)
                _events = _prof.key_averages()
                _time = None
                for _event in _events:
                    if self.pattern.match(_event.key):
                        if _event.count == 30:
                            _time = _event.cuda_time_total / _event.count
                return _time
            time   = _profile_forward_1()
        if time_t is None:
            def _profile_forward_2():
                with profile(activities=[ProfilerActivity.CUDA], record_shapes=True) as _prof:
                    for _ in range(30):
                        _C = torch.matmul(l, r.t())
                _events = _prof.key_averages()
                _time = None
                for _event in _events:
                    if self.pattern.match(_event.key):
                        if _event.count == 30:
                            _time = _event.cuda_time_total / _event.count
                return _time
            time_t = _profile_forward_2()
        if P:
            print("forward")
            print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=10))
        return time, time_t

    def profile_backward1(self, M, N, K, P):
        l  = torch.randn(M, N, device=self.device, dtype=self.dtype) 
        r  = torch.randn(M, K, device=self.device, dtype=self.dtype) 
        with profile(activities=[ProfilerActivity.CUDA], record_shapes=True) as prof:
            for _ in range(30):
                C1 = torch.matmul(r.t(), l)
            for _ in range(31):
                C2 = torch.matmul(l.t(), r)
            
        events = prof.key_averages()
        time, time_t = None, None
        for event in events:
            if self.pattern.match(event.key):
                if event.count == 30:
                    time = event.cuda_time_total / event.count
                elif event.count == 31:
                    time_t = event.cuda_time_total / event.count
        if time is None:
            def _profile_backward1_1():
                with profile(activities=[ProfilerActivity.CUDA], record_shapes=True) as _prof:
                    for _ in range(30):
                        _C = torch.matmul(r.t(), l)
                _events = _prof.key_averages()
                _time = None
                for _event in _events:
                    if self.pattern.match(_event.key):
                        if _event.count == 30:
                            _time = _event.cuda_time_total / _event.count
                return _time
            time   = _profile_backward1_1()
        if time_t is None:
            def _profile_backward1_2():
                with profile(activities=[ProfilerActivity.CUDA], record_shapes=True) as _prof:
                    for _ in range(30):
                        _C = torch.matmul(l.t(), r)
                _events = _prof.key_averages()
                _time = None
                for _event in _events:
                    if self.pattern.match(_event.key):
                        if _event.count == 30:
                            _time = _event.cuda_time_total / _event.count
                return _time
            time_t = _profile_backward1_2()
        if P:
            print("backward1")
            print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=10))
        return time, time_t

    def profile_backward2(self, M, N, K, P):

        l  = torch.randn(M, N, device=self.device, dtype=self.dtype) 
        rt = torch.randn(N, K, device=self.device, dtype=self.dtype) 
        r  = torch.randn(K, N, device=self.device, dtype=self.dtype) 
        with profile(activities=[ProfilerActivity.CUDA], record_shapes=True) as prof:
            for _ in range(30):
                C1 = torch.matmul(l, r.t())
            for _ in range(31):
                C2 = torch.matmul(l, rt)
            
        events = prof.key_averages()
        time, time_t = None, None
        for event in events:
            if self.pattern.match(event.key):
                if event.count == 30:
                    time = event.cuda_time_total / event.count
                elif event.count == 31:
                    time_t = event.cuda_time_total / event.count
        if time is None:
            def _profile_backward2_1():
                with profile(activities=[ProfilerActivity.CUDA], record_shapes=True) as _prof:
                    for _ in range(30):
                        _C = torch.matmul(l, r.t())
                _events = _prof.key_averages()
                _time = None
                for _event in _events:
                    if self.pattern.match(_event.key):
                        if _event.count == 30:
                            _time = _event.cuda_time_total / _event.count
                return _time
            time   = _profile_backward2_1()
        if time_t is None:
            def _profile_backward2_2():
                with profile(activities=[ProfilerActivity.CUDA], record_shapes=True) as _prof:
                    for _ in range(30):
                        _C = torch.matmul(l, rt)
                _events = _prof.key_averages()
                _time = None
                for _event in _events:
                    if self.pattern.match(_event.key):
                        if _event.count == 30:
                            _time = _event.cuda_time_total / _event.count
                return _time
            time_t = _profile_backward2_2()
        if P:
            print("backward2")
            print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=10))
        return time, time_t

    def show(self):
        pass

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Transpose Profiler Configuration")

    # 添加参数
    parser.add_argument("--batch", "-b", type=int, required=True, help="Batch size")
    parser.add_argument("--seq_len", "-s", type=int, required=True, help="Sequence length")
    parser.add_argument("--hidden_size", "-d", type=int, required=True, help="Hidden size")
    parser.add_argument("--tp_size", "-t", type=int, required=True, help="Tensor parallel size")
    parser.add_argument("--test_only", "-to", action="store_true", help="print test info")
    parser.add_argument("--print_all", "-pa", action="store_true", help="print all info")

    # 解析参数
    args = parser.parse_args()

    t = TransposeProfiler(args.test_only, args.print_all, 
                          args.batch, args.seq_len,
                          args.hidden_size, args.tp_size)
    t.show()


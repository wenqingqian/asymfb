
_GLOBAL_ARGS = None
_GLOBAL_MEM_BUFFER = None
_GLOBAL_TOKENIZER = None

def set_global_args(args):
    global _GLOBAL_ARGS
    assert _GLOBAL_ARGS is None
    _GLOBAL_ARGS = args

def get_args():
    global _GLOBAL_ARGS
    return _GLOBAL_ARGS

def initialize_global_mem_buffer():
    from .mem_agent import GlobalMemoryBuffer
    global _GLOBAL_MEM_BUFFER
    _GLOBAL_MEM_BUFFER = GlobalMemoryBuffer()

def get_global_mem_buffer():
    global _GLOBAL_MEM_BUFFER
    return _GLOBAL_MEM_BUFFER

def set_global_tokenizer(t):
    global _GLOBAL_TOKENIZER
    _GLOBAL_TOKENIZER = t

def get_tokenizer():
    global _GLOBAL_TOKENIZER
    return _GLOBAL_TOKENIZER

# ==========================================================

_GLOBAL_VARIABLES_FIRST_POSTPROCESS = None

_GLOBAL_VARIABLES_DOING_RECOMPUTATION = None

_GLOBAL_VARIABLES_DOING_PREPOST_PROCESS = None

def set_first_postprocess(f):
    global _GLOBAL_VARIABLES_FIRST_POSTPROCESS
    _GLOBAL_VARIABLES_FIRST_POSTPROCESS = f

def get_first_postprocess():
    global _GLOBAL_VARIABLES_FIRST_POSTPROCESS
    if _GLOBAL_VARIABLES_FIRST_POSTPROCESS is None:
        _GLOBAL_VARIABLES_FIRST_POSTPROCESS = False
    return _GLOBAL_VARIABLES_FIRST_POSTPROCESS

def set_doing_recomputation(f):
    global _GLOBAL_VARIABLES_DOING_RECOMPUTATION
    _GLOBAL_VARIABLES_DOING_RECOMPUTATION = f

def get_doing_recomputation():
    global _GLOBAL_VARIABLES_DOING_RECOMPUTATION
    if _GLOBAL_VARIABLES_DOING_RECOMPUTATION is None:
        _GLOBAL_VARIABLES_DOING_RECOMPUTATION = False
    return _GLOBAL_VARIABLES_DOING_RECOMPUTATION

def get_doing_pre_post_process():
    global _GLOBAL_VARIABLES_DOING_PREPOST_PROCESS
    if _GLOBAL_VARIABLES_DOING_PREPOST_PROCESS is None:
        _GLOBAL_VARIABLES_DOING_PREPOST_PROCESS = False
    return _GLOBAL_VARIABLES_DOING_PREPOST_PROCESS

def set_doing_pre_post_process(f):
    global _GLOBAL_VARIABLES_DOING_PREPOST_PROCESS
    _GLOBAL_VARIABLES_DOING_PREPOST_PROCESS = f
import torch
from .logging import do_log

_MODEL = None
_MARKED_ID = None
_MARKED_PARAM = None
_TEST_PARAM = None

def set_global_model(model):
    global _MODEL
    _MODEL = model
    if torch.distributed.get_rank() == 0:
        mark_name = "module.module.language_model.encoder.layers.0.self_attention.query_key_value.0.weight"
    else:
        mark_name = "module.module.language_model.encoder.layers.0.self_attention.query_key_value.weight"

def get_global_model():
    global _MODEL
    return _MODEL

def mark(param):
    global _MARKED_PARAM
    if _MARKED_PARAM == None:
        _MARKED_PARAM = param

def get_marked():
    global _MARKED_PARAM
    return _MARKED_PARAM

def set_test_param(param):
    global _TEST_PARAM
    _TEST_PARAM = param

def touch_param(tag="", test_param=None):
    global _MARKED_PARAM, _TEST_PARAM
    if _MARKED_PARAM == None:
        return

    if test_param == None:
        test_param = _TEST_PARAM

    if _MARKED_PARAM.data_ptr() == test_param.data_ptr():
        do_log(None, tag+" succeeded for touch_param!")
    else:
        do_log(None, tag+" failed for touch_param!")
    assert _MARKED_PARAM.data_ptr() == test_param.data_ptr()
    # touched_val = _MARKED_PARAM[314:426]
    # touched_test = test_param[314:426]

    # assert torch.all(touched_val == touched_test)

    # _MARKED_PARAM[314:426] = touched_val + 1
    # assert test_param[314:426] == touched_val + 1
    # _MARKED_PARAM[314:426] = touched_val


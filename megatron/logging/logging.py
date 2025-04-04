import torch
import time

_LOG_TIMER = 0
_LOG_ACC = 0

_LOG_TIMER_BLOCK = 0
_LOG_ACC_BLOCK = 0

def log_unoverlapped_comm_time(start=True):
    global _LOG_TIMER
    global _LOG_ACC
    if start==True:
        _LOG_TIMER = time.time()
    else:
        period = time.time() - _LOG_TIMER
        _LOG_ACC += period

def log_blocking_comm_time(start=True):
    global _LOG_TIMER_BLOCK
    global _LOG_ACC_BLOCK
    if start==True:
        _LOG_TIMER_BLOCK = time.time()
    else:
        period = time.time() - _LOG_TIMER_BLOCK
        _LOG_ACC_BLOCK += period

def get_avg_unoverlapped_comm_time(iteration):
    global _LOG_ACC
    global _LOG_ACC_BLOCK
    return _LOG_ACC / iteration, _LOG_ACC_BLOCK / iteration
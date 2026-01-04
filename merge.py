import os
import json
import glob
import re

# --- 1. 配置 ---
# 请在此处修改为您存放多个 GPU trace json 文件的文件夹路径
INPUT_DIRECTORY = "./data/output/hipprof_log/"  # <--- 修改这里

# 定义合并后的输出文件名
OUTPUT_FILENAME = "perfetto_compatible_trace.json"
# --- 结束配置 ---


def natural_sort_key(s):
    """
    为线程名提供自然排序的 key。
    例如: "Stream 7" 会排在 "Stream 23" 之前。
    """
    # 将 "MainThread" 或 "python" 这样的主要线程排在最前面
    s_lower = s.lower()
    if "mainthread" in s_lower or "python" in s_lower:
        return (-1, s) # -1 确保它在最前
    
    # 对 "Stream <number>" 或 "CUDA stream <number>" 进行特殊处理
    match = re.search(r'(\d+)', s)
    if match:
        # (0, 数字, 名字) -> 确保所有 stream 在 main 之后，并按数字排序
        return (0, int(match.group(1)), s)
    
    # 其他线程按字母顺序排在最后
    return (1, s)


def merge_traces_for_perfetto(directory, output_file):
    """
    通过重映射 PID 和 TID 来合并 trace 文件，以在 Perfetto UI 中强制实现排序。
    """
    search_pattern = os.path.join(directory, "*.json")
    json_files = sorted(glob.glob(search_pattern))

    if not json_files:
        print(f"错误：在文件夹 '{directory}' 中没有找到任何 .json 文件。")
        return

    print("--- Pass 1: 发现 PIDs 和 TIDs ---")
    
    all_files_data = []
    pid_map = {}
    next_new_pid = 0

    for file_path in json_files:
        print(f"分析文件: {os.path.basename(file_path)}")
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        events = data.get('traceEvents', [])
        if not events:
            continue

        # 发现此文件的原始 PID
        original_pid = None
        for event in events:
            if 'pid' in event:
                original_pid = event['pid']
                break
        
        if original_pid is None:
            continue
            
        # 分配新的 PID
        if original_pid not in pid_map:
            pid_map[original_pid] = next_new_pid
            print(f"  原始 PID: {original_pid} -> 新 PID: {next_new_pid}")
            next_new_pid += 1

        # 发现此文件中的所有线程 (TID 和名字)
        threads = {} # original_tid -> thread_name
        for event in events:
            if event.get('ph') == 'M' and event.get('name') == 'thread_name':
                tid = event.get('tid')
                name = event.get('args', {}).get('name', f'TID {tid}')
                if tid is not None:
                    threads[tid] = name
        
        all_files_data.append({
            'path': file_path,
            'events': events,
            'original_pid': original_pid,
            'threads': threads
        })

    print("\n--- Pass 2: 重映射并合并事件 ---")
    
    final_events = []
    base_metadata = {}
    if all_files_data:
        # 使用第一个文件的元数据作为基础
        with open(all_files_data[0]['path'], 'r', encoding='utf-8') as f:
            base_metadata = json.load(f)
        if 'traceEvents' in base_metadata:
            del base_metadata['traceEvents']

    # 按文件顺序（即期望的进程顺序）处理
    for file_data in all_files_data:
        original_pid = file_data['original_pid']
        new_pid = pid_map[original_pid]
        
        # --- 为当前进程创建 TID 映射 ---
        # 1. 获取所有线程
        threads_in_process = file_data['threads'] # {original_tid: name}
        
        # 2. 根据名字进行自然排序
        sorted_tids = sorted(threads_in_process.keys(), key=lambda tid: natural_sort_key(threads_in_process.get(tid, '')))
        
        # 3. 创建从原始 TID 到新 TID 的映射
        tid_map = {original_tid: new_tid for new_tid, original_tid in enumerate(sorted_tids)}
        
        rank_name = os.path.basename(file_data['path']).split('.')[0].split('_')[-1]
        print(f"处理 Rank {rank_name} (新 PID {new_pid}):")
        for original_tid, new_tid in tid_map.items():
            print(f"  - 原始 TID: {original_tid} ('{threads_in_process.get(original_tid, '')}') -> 新 TID: {new_tid}")
            
        # --- 重写并添加事件 ---
        for event in file_data['events']:
            # 复制事件以避免修改原始数据
            new_event = event.copy()
            
            # 重写 PID
            if 'pid' in new_event:
                new_event['pid'] = new_pid
            
            # 重写 TID
            if 'tid' in new_event:
                original_tid = new_event['tid']
                # 如果 TID 在我们的映射中，则重写它
                if original_tid in tid_map:
                    new_event['tid'] = tid_map[original_tid]
                # 有些事件可能没有对应的 thread_name (例如 GPU Ctx)，保留其原始ID或给一个默认值
                # else:
                #    new_event['tid'] = -1 # Or some other default
            
            final_events.append(new_event)

    final_trace = base_metadata
    final_trace['traceEvents'] = final_events

    output_path = os.path.join(directory, output_file)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(final_trace, f)
        
    print(f"\n合并成功！输出文件已保存至: {output_path}")
    print("此文件已为 Perfetto UI 进行 PID 和 TID 优化排序。")


if __name__ == "__main__":
    if not os.path.isdir(INPUT_DIRECTORY):
        print(f"错误：指定的文件夹 '{INPUT_DIRECTORY}' 不存在。")
    else:
        merge_traces_for_perfetto(INPUT_DIRECTORY, OUTPUT_FILENAME)

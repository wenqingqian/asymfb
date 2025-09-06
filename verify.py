
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import re
from pathlib import Path

class RankVisualization:
    def __init__(self):
        # 日志中的全称 -> 统一缩写映射
        self.op_mapping = {
            'forward_step_preprocess': 'fpre',
            'forward_step_main': 'fmain', 
            'forward_step_postprocess': 'fpost',
            'backward_step_preprocess': 'bpre',
            'backward_step_main': 'bmain',
            'backward_step_postprocess': 'bpost'
        }
        
        # 构造表格用的字符串就是统一缩写，无需额外映射
        
        # 操作颜色映射
        self.op_colors = {
            'fpre': '#FF6B6B',   # 红色系
            'fmain': '#4ECDC4',  # 青色系  
            'fpost': '#45B7D1',  # 蓝色系
            'bpre': '#96CEB4',   # 绿色系
            'bmain': '#FFEAA7',  # 黄色系
            'bpost': '#DDA0DD'   # 紫色系
        }
        
        self.gray_color = '#CCCCCC'  # 未执行的颜色
        self.white_color = '#FFFFFF'  # null的颜色
    def get_display_text(self, op, op_counts, rank, current_step_index):
            """获取要显示的文本，包括执行次数"""
            if op == 'null':
                return ''
            
            # 查找该操作在当前位置的执行次数
            if rank in op_counts and op in op_counts[rank]:
                counts = op_counts[rank][op]
                # 对于相同操作的多次执行，按顺序显示对应的计数
                op_occurrence = 0
                for step_idx in range(current_step_index + 1):
                    if isinstance(rank_steps[rank][step_idx], tuple):
                        op1, op2 = rank_steps[rank][step_idx]
                        if op in [op1, op2]:
                            op_occurrence += 1
                    elif rank_steps[rank][step_idx] == op:
                        op_occurrence += 1
                        
                if op_occurrence <= len(counts):
                    return f"{op}({counts[op_occurrence - 1]})"
            
            return op
    def parse_rank_definition(self, rank_def):
        """解析rank定义字符串，处理相邻操作合并"""
        # 移除rank标识
        content = re.sub(r'rank\d+(-\d+)?:\s*', '', rank_def)
        
        steps = []
        i = 0
        while i < len(content):
            if content[i] == '(':
                # 找到匹配的右括号
                bracket_count = 1
                j = i + 1
                while j < len(content) and bracket_count > 0:
                    if content[j] == '(':
                        bracket_count += 1
                    elif content[j] == ')':
                        bracket_count -= 1
                    j += 1
                
                if bracket_count == 0:
                    # 提取括号内容和重复次数
                    bracket_content = content[i+1:j-1]
                    # 查找*后的数字
                    k = j
                    while k < len(content) and content[k] == '*':
                        k += 1
                    num_start = k
                    while k < len(content) and content[k].isdigit():
                        k += 1
                    
                    if num_start < k:
                        count = int(content[num_start:k])
                        # 解析括号内的操作
                        inner_ops = bracket_content.split('-')
                        for _ in range(count):
                            steps.extend(inner_ops)
                        i = k
                    else:
                        i = j
                else:
                    i += 1
            else:
                # 查找下一个特殊字符
                j = i
                while j < len(content) and content[j] not in '()*-+':
                    j += 1
                
                if i < j:
                    token = content[i:j]
                    if j < len(content) and content[j] == '*':
                        # 处理 token*number 形式
                        k = j + 1
                        while k < len(content) and content[k].isdigit():
                            k += 1
                        if k > j + 1:
                            count = int(content[j+1:k])
                            steps.extend([token] * count)
                            i = k
                        else:
                            steps.append(token)
                            i = j
                    else:
                        steps.append(token)
                        i = j
                else:
                    # 跳过分隔符
                    i += 1
        
        # 构造用的字符串已经是统一格式，无需转换
        steps = [step for step in steps if step]  # 移除空字符串
        
        # 处理相邻的pre/post操作合并
        merged_steps = []
        i = 0
        while i < len(steps):
            current = steps[i]
            
            # 检查是否有相邻的pre/post操作需要合并
            if (i + 1 < len(steps) and 
                self._should_merge(current, steps[i + 1])):
                merged_steps.append((current, steps[i + 1]))
                i += 2
            else:
                merged_steps.append(current)
                i += 1
                
        return merged_steps
    
    def _should_merge(self, op1, op2):
        """判断两个操作是否应该合并 - 基于pre/post而不是f/b"""
        # 提取操作类型（pre, post, main）
        def get_op_type(op):
            if op.endswith('pre'):
                return 'pre'
            elif op.endswith('post'):
                return 'post'
            elif op.endswith('main'):
                return 'main'
            return None
        
        type1 = get_op_type(op1)
        type2 = get_op_type(op2)
        
        # pre和post操作相邻时需要合并，不管是f还是b
        merge_type = ('pre', 'post')
        return (type1 in merge_type and type2 in merge_type)

    def generate_rank_steps(self):
        """根据给定的规则生成完整的rank_steps"""
        rank_definitions = [
            "rank0: fpre-null-(fpre-fmain)*3-(bpre-fpre-fmain)*12-(bpre-null)*3-bpre",
            "rank1: fpre-fmain-(fpre-null)*2-fpre-(bmain-bpre-fpre)*12-(bmain-bpre)*4", 
            "rank2: fpre-fmain-(fpre-null)*2-fpre-(bmain-bpre-fpre)*12-(bmain-bpre)*4",
            "rank3: fpre-fmain-(fpre-null)*2-fpre-(bmain-bpre-fpre)*12-(bmain-bpre)*4",
            "rank4: null*4-(fpost-bpost-fmain)*15-fpost-bpost",
            "rank5: null*3-fmain-(fpost-bpost-bmain)*16",
            "rank6: null*3-fmain-(fpost-bpost-bmain)*16", 
            "rank7: null*3-fmain-(fpost-bpost-bmain)*16"
        ]
        
        rank_steps = {}
        max_length = 0
        
        for rank_def in rank_definitions:
            rank_num = int(re.search(r'rank(\d+)', rank_def).group(1))
            steps = self.parse_rank_definition(rank_def)
            rank_steps[rank_num] = steps
            max_length = max(max_length, len(steps))
        
        # 补齐长度
        for rank in rank_steps:
            while len(rank_steps[rank]) < max_length:
                rank_steps[rank].append('null')
                
        return rank_steps
    
    def load_rank_logs(self, rank_steps):
        """加载各rank的执行日志"""
        executed_ops = {}
        op_counts = {}  # 记录每个操作的执行次数
        
        for rank in rank_steps.keys():
            log_file = Path(f"call_map_rank_{rank}.log")
            executed_ops[rank] = []
            op_counts[rank] = {}
            
            if log_file.exists():
                with open(log_file, 'r') as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            # 提取操作名称和计数
                            match = re.match(r'([^(]+)\((\d+)\)', line)
                            if match:
                                full_op_name = match.group(1)
                                count = int(match.group(2))
                                
                                if full_op_name in self.op_mapping:
                                    op_short_name = self.op_mapping[full_op_name]
                                    executed_ops[rank].append(op_short_name)
                                    
                                    # 记录操作执行次数
                                    if op_short_name not in op_counts[rank]:
                                        op_counts[rank][op_short_name] = []
                                    op_counts[rank][op_short_name].append(count)
            else:
                assert 0
            
        return executed_ops, op_counts
    
    def find_execution_progress(self, rank_steps, executed_ops, op_counts):
        """找到每个rank的执行进度"""
        progress = {}
        anomalies = []
        
        for rank in rank_steps:
            expected_steps = rank_steps[rank]
            actual_ops = executed_ops.get(rank, [])
            
            # 找到最长连续匹配
            max_match = 0
            step_index = 0  # 在expected_steps中的位置
            
            for i, step in enumerate(expected_steps):
                if step == 'null':
                    continue
                    
                if isinstance(step, tuple):
                    # 合并的操作 - 检查两个操作是否都被执行
                    op1, op2 = step
                    # 对于合并操作，只要有一个匹配就算执行了这个step
                    if (step_index < len(actual_ops) and 
                        (actual_ops[step_index] in [op1, op2])):
                        if (step_index + 1 < len(actual_ops) and 
                            actual_ops[step_index + 1] in [op1, op2] and
                            actual_ops[step_index + 1] != actual_ops[step_index]):
                            # 两个都执行了
                            step_index += 2
                            max_match += 1
                        else:
                            # 只执行了一个
                            step_index += 1
                            max_match += 1
                    else:
                        break
                else:
                    # 单个操作
                    if step_index < len(actual_ops) and actual_ops[step_index] == step:
                        step_index += 1
                        max_match += 1
                    else:
                        break
            
            progress[rank] = max_match
            
            # 检查异常（跳跃执行）
            if len(actual_ops) > step_index:
                anomalies.append(f"Rank {rank}: 检测到跳跃执行，实际执行{len(actual_ops)}个操作，但连续匹配只有{step_index}个")
        
        return progress, anomalies
    
    def visualize(self, rank_steps, executed_ops, op_counts):
        """可视化rank执行表格"""
        progress, anomalies = self.find_execution_progress(rank_steps, executed_ops, op_counts)
        
        if anomalies:
            print("检测到异常:")
            for anomaly in anomalies:
                print(f"  - {anomaly}")
        
        ranks = sorted(rank_steps.keys())
        max_steps = max(len(steps) for steps in rank_steps.values())
        
        fig, ax = plt.subplots(figsize=(max_steps * 1, len(ranks) * 0.6))
        
        executed_count = 0
        for i, rank in enumerate(ranks):
            steps = rank_steps[rank]
            rank_progress = progress.get(rank, 0)
            executed_count += len(executed_ops.get(rank, []))
            
            step_index = 0
            for j, step in enumerate(steps):
                if step == 'null':
                    # null显示为白色
                    rect = patches.Rectangle((j, len(ranks) - 1 - i), 1, 1, 
                                           linewidth=1, edgecolor='black', 
                                           facecolor=self.white_color)
                    ax.add_patch(rect)
                elif isinstance(step, tuple):
                    # 合并的操作
                    op1, op2 = step
                    executed = step_index < rank_progress
                    
                    # 左半部分
                    color1 = self.op_colors.get(op1, self.gray_color) if executed else self.gray_color
                    rect1 = patches.Rectangle((j, len(ranks) - 1 - i), 0.5, 1,
                                            linewidth=1, edgecolor='black',
                                            facecolor=color1)
                    ax.add_patch(rect1)
                    
                    # 右半部分  
                    color2 = self.op_colors.get(op2, self.gray_color) if executed else self.gray_color
                    rect2 = patches.Rectangle((j + 0.5, len(ranks) - 1 - i), 0.5, 1,
                                            linewidth=1, edgecolor='black', 
                                            facecolor=color2)
                    ax.add_patch(rect2)
                    
                    # 添加文本 - 无论是否执行都显示操作名
                    text1 = self.get_display_text(op1, op_counts, rank, j) if executed else op1
                    text2 = self.get_display_text(op2, op_counts, rank, j) if executed else op2
                    ax.text(j + 0.25, len(ranks) - 1 - i + 0.5, text1, 
                           ha='center', va='center', fontsize=7)
                    ax.text(j + 0.75, len(ranks) - 1 - i + 0.5, text2,
                           ha='center', va='center', fontsize=7)
                    
                    step_index += 1
                else:
                    # 单个操作
                    executed = step_index < rank_progress
                    color = self.op_colors.get(step, self.gray_color) if executed else self.gray_color
                    
                    rect = patches.Rectangle((j, len(ranks) - 1 - i), 1, 1,
                                           linewidth=1, edgecolor='black',
                                           facecolor=color)
                    ax.add_patch(rect)
                    
                    # 添加文本 - 无论是否执行都显示操作名
                    if step != 'null':
                        display_text = self.get_display_text(step, op_counts, rank, j) if executed else step
                        ax.text(j + 0.5, len(ranks) - 1 - i + 0.5, display_text,
                               ha='center', va='center', fontsize=9)
                    
                    step_index += 1
        
        # 设置坐标轴
        ax.set_xlim(0, max_steps)
        ax.set_ylim(0, len(ranks))
        ax.set_xticks(np.arange(0, max_steps + 1, 5))
        ax.set_yticks(np.arange(len(ranks)) + 0.5)
        ax.set_yticklabels([f'Rank {rank}' for rank in reversed(ranks)])
        ax.set_xlabel('Execution Steps')
        ax.set_title(f'Rank Execution Visualization (Total executed: {executed_count} operations)')
        
        # 添加网格
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        plt.savefig("./e.png")

# 使用示例
if __name__ == "__main__":
    visualizer = RankVisualization()
    
    # 生成rank步骤
    rank_steps = visualizer.generate_rank_steps()
    
    print("生成的Rank步骤:")
    for rank, steps in rank_steps.items():
        print(f"Rank {rank}: {steps}")
    
    # 加载执行日志
    executed_ops, op_counts = visualizer.load_rank_logs(rank_steps)
    
    print("\n执行的操作:")
    for rank, ops in executed_ops.items():
        print(f"Rank {rank}: {ops}")
    
    print("\n操作执行次数:")
    for rank, counts in op_counts.items():
        print(f"Rank {rank}: {counts}")
    
    # 可视化
    visualizer.visualize(rank_steps, executed_ops, op_counts)
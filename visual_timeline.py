import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
import matplotlib.patches as mpatches
import re
import os
from pathlib import Path

def load_timeline_data(file_paths):
    """
    加载所有timeline文件的数据
    """
    all_data = {}
    
    for i, file_path in enumerate(file_paths):
        if os.path.exists(file_path):
            try:
                df = pd.read_csv(file_path)
                # 清理列名中的空格
                df.columns = df.columns.str.strip()
                all_data[i] = df
                print(f"成功加载 {file_path}: {len(df)} 条记录")
            except Exception as e:
                print(f"加载 {file_path} 时出错: {e}")
        else:
            print(f"文件不存在: {file_path}")
    
    return all_data

def extract_operation_name(func_name):
    """
    从函数名中提取操作名（去掉括号中的次数）
    """
    # 使用正则表达式去掉括号中的数字
    base_name = re.sub(r'\(\d+\)', '', func_name)
    return base_name

def get_operation_config():
    """
    获取操作的配置信息（颜色和简写）
    """
    # 操作名简写映射 - 可以轻松修改
    operation_short_names = {
        'forward_step_preprocess': 'fpre',
        'forward_step_main': 'fmain', 
        'forward_step_postprocess': 'fpost',
        'backward_step_preprocess': 'bpre',
        'backward_step_main': 'bmain',
        'backward_step_postprocess': 'bpost'
    }
    
    # 操作颜色映射 - 可以轻松修改
    operation_colors = {
        'forward_step_preprocess': '#FF6B6B',
        'forward_step_main': '#4ECDC4',
        'forward_step_postprocess': '#45B7D1', 
        'backward_step_preprocess': '#96CEB4',
        'backward_step_main': '#FFEAA7',
        'backward_step_postprocess': '#DDA0DD'
    }
    
    return operation_short_names, operation_colors

def plot_timeline(all_data, output_file='timeline_visualization.png'):
    """
    绘制时间线图表
    """
    if not all_data:
        print("No data to plot")
        return
    
    # 找到所有数据的最小开始时间
    min_start_time = float('inf')
    max_end_time = float('-inf')
    
    for rank, df in all_data.items():
        if len(df) > 0:
            min_start_time = min(min_start_time, df['start'].min())
            max_end_time = max(max_end_time, df['end'].max())
    
    print(f"Time range: {min_start_time:.6f} - {max_end_time:.6f}")
    
    # 创建图表
    fig, ax = plt.subplots(figsize=(64, 10))
    
    # 获取操作配置
    short_names, color_map = get_operation_config()
    
    # 设置Y轴位置（rank 0在顶部，标签在中间）
    num_ranks = len(all_data)
    rank_height = 0.8  # 每个rank的高度
    rank_spacing = 1.0  # rank之间的间距
    
    # 为每个rank分配y位置，确保标签在中间
    rank_positions = {}
    rank_centers = {}
    for i, rank in enumerate(sorted(all_data.keys())):
        y_bottom = (num_ranks - i - 1) * rank_spacing
        rank_positions[rank] = y_bottom
        rank_centers[rank] = y_bottom + rank_height / 2
    
    # 绘制每个rank的时间线
    for rank, df in all_data.items():
        y_pos = rank_positions[rank]
        
        for idx, row in df.iterrows():
            # 提取操作名
            op_name = extract_operation_name(row['func_name'])
            
            # 计算相对时间（相对于最小开始时间）
            start_rel = row['start'] - min_start_time
            end_rel = row['end'] - min_start_time
            duration = end_rel - start_rel
            
            # 获取颜色
            color = color_map.get(op_name, 'gray')
            
            # 绘制矩形
            rect = Rectangle((start_rel, y_pos), duration, rank_height,
                           facecolor=color, edgecolor='black', linewidth=0.5, alpha=0.8)
            ax.add_patch(rect)
            
            # 添加文本标注（使用简写）
            text_x = start_rel + duration / 2
            text_y = y_pos + rank_height / 2
            short_name = short_names.get(op_name, op_name)
            
            # 如果操作时间足够长，添加操作名和时间
            if duration > (max_end_time - min_start_time) * 0.01:  # 如果持续时间超过总时间的1%
                ax.text(text_x, text_y, f'{short_name}\n{duration:.3f}s', 
                       ha='center', va='center', fontsize=8, 
                       bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.7))
            elif duration > (max_end_time - min_start_time) * 0.005:  # 如果持续时间超过总时间的0.5%
                ax.text(text_x, text_y, short_name, 
                       ha='center', va='center', fontsize=7, rotation=0)
    
    # 设置坐标轴范围，确保所有rank都完全显示
    ax.set_xlim(0, max_end_time - min_start_time)
    ax.set_ylim(-0.1, num_ranks * rank_spacing - 0.1)
    
    # 设置Y轴标签（标在每个rank的中心）
    ax.set_yticks([rank_centers[rank] for rank in sorted(all_data.keys())])
    ax.set_yticklabels([f'Rank {rank}' for rank in sorted(all_data.keys())])
    
    # 设置X轴标签
    ax.set_xlabel('Time (seconds)', fontsize=12)
    ax.set_ylabel('Rank', fontsize=12)
    ax.set_title('Distributed Training Timeline (8 GPUs)', fontsize=14, fontweight='bold')
    
    # 创建图例（使用简写）
    legend_patches = []
    for op_name, color in color_map.items():
        short_name = short_names.get(op_name, op_name)
        legend_patches.append(mpatches.Patch(color=color, label=f'{short_name} ({op_name})'))
    
    ax.legend(handles=legend_patches, loc='upper right', bbox_to_anchor=(1, 1))
    
    # 设置网格
    ax.grid(True, alpha=0.3, axis='x')
    
    # 调整布局
    plt.tight_layout()
    
    # 保存图片
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"Timeline chart saved as: {output_file}")

def main():
    """
    Main function
    """
    # 定义文件路径
    file_paths = [f'timeline.{i}.csv' for i in range(8)]
    
    print("Loading timeline data...")
    all_data = load_timeline_data(file_paths)
    
    if all_data:
        print(f"Successfully loaded data for {len(all_data)} ranks")
        plot_timeline(all_data)
    else:
        print("No valid data files found")

if __name__ == "__main__":
    main()
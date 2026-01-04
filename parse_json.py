import json
from typing import Any, Dict, List

def print_json_structure(data: Any, indent: int = 0, max_list_items: int = 2) -> None:
    """
    递归打印 JSON 数据的结构，并展示部分示例值
    :param data: 解析后的 JSON 数据（dict/list/基础类型）
    :param indent: 缩进级别（内部使用，无需手动传）
    :param max_list_items: 列表类型最多展示的示例元素数量
    """
    # 定义缩进符，让结构更清晰
    indent_str = "  " * indent
    
    # 处理字典类型（JSON 对象）
    if isinstance(data, dict):
        print(f"{indent_str}└── 字典 (dict)，包含 {len(data)} 个键：")
        for key, value in data.items():
            print(f"{indent_str}  ├── 键: '{key}'")
            print_json_structure(value, indent + 2, max_list_items)
    
    # 处理列表类型（JSON 数组）
    elif isinstance(data, list):
        print(f"{indent_str}└── 列表 (list)，共 {len(data)} 个元素：")
        # 只展示前 max_list_items 个元素作为示例
        show_items = data[:max_list_items]
        for i, item in enumerate(show_items):
            print(f"{indent_str}  ├── 索引 [{i}] (示例)：")
            print_json_structure(item, indent + 2, max_list_items)
        # 如果列表元素超过展示数量，提示剩余数量
        if len(data) > max_list_items:
            print(f"{indent_str}  └── ... 还有 {len(data) - max_list_items} 个元素未展示")
    
    # 处理基础数据类型（字符串、数字、布尔、None）
    else:
        type_name = type(data).__name__
        # 对字符串做截断，避免超长内容刷屏
        if isinstance(data, str) and len(data) > 50:
            value_str = f"'{data[:50]}...' (长度: {len(data)})"
        else:
            value_str = repr(data)  # 保留原始格式（如字符串带引号）
        print(f"{indent_str}└── 类型: {type_name}，值: {value_str}")

def load_and_analyze_json(file_path: str, max_list_examples: int = 2, a = 1) -> None:
    """
    加载 JSON 文件并分析其结构、打印示例
    :param file_path: JSON 文件路径
    :param max_list_examples: 列表类型最多展示的示例数量
    """
    try:
        # 1. 读取并解析 JSON 文件
        with open(file_path, 'r', encoding='utf-8') as f:
            json_data = json.load(f)
        
        print("=" * 60)
        print(f"JSON 文件结构分析：{file_path}")
        print("=" * 60)
        print(json_data['traceEvents'][a])
        # 2. 打印结构和示例
        # print_json_structure(json_data, max_list_items=max_list_examples)
        
        # 3. 额外提取指定示例（可选：根据需求自定义）
        print("\n" + "=" * 60)
        print("自定义示例提取：")
        print("=" * 60)
        # 示例1：如果是列表，提取第一个完整元素
        if isinstance(json_data, list) and len(json_data) > 0:
            print("✅ 列表第一个完整元素：")
            print(json.dumps(json_data[0], ensure_ascii=False, indent=2))
        # 示例2：如果是字典，提取某个特定键的示例（按需修改）
        elif isinstance(json_data, dict):
            # 比如提取 "data" 键的内容（可根据你的 JSON 调整）
            if "data" in json_data:
                print("✅ 键 'data' 的内容：")
                print(json.dumps(json_data["data"], ensure_ascii=False, indent=2))
    
    except FileNotFoundError:
        print(f"错误：文件 {file_path} 不存在！")
    except json.JSONDecodeError as e:
        print(f"错误：JSON 解析失败 → {e}")
    except Exception as e:
        print(f"未知错误 → {e}")

# ==================== 调用示例 ====================
if __name__ == "__main__":
    # 替换为你的 JSON 文件路径
    json_file_path = "./data/output/hipprof_log/result_157280_1.json"
    # 分析结构，列表最多展示2个示例元素
    load_and_analyze_json(json_file_path, max_list_examples=5, a=10000)
"""
测试脚本：验证子结构构建失败的各种情况
"""
from rdkit import Chem
from rdkit.Chem import BRICS
from mmpk.brics import get_substructure

# 测试用例
test_cases = [
    # (SMILES, 描述, 预期是否失败)
    ("CCO", "正常分子（乙醇）", False),
    ("c1ccccc1", "苯环", False),
    ("", "空字符串", True),
    ("INVALID", "无效SMILES", True),
    ("C", "单个碳原子", False),
    ("[H]", "单个氢原子", False),
    ("C(=O)O", "甲酸", False),
    ("CC(C)(C)C", "新戊烷（无可断裂键）", False),
    (None, "None值", True),
    ("C1CC1C2CCC2", "复杂环状结构", False),
]

print("=" * 80)
print("测试子结构构建失败处理")
print("=" * 80)

for smi, desc, should_fail in test_cases:
    print(f"\n测试: {desc}")
    print(f"SMILES: {smi}")
    print(f"预期失败: {should_fail}")
    print("-" * 80)

    try:
        # 测试1: RDKit能否解析SMILES
        if smi is None:
            print("❌ 输入为None")
            mol = None
        else:
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                print(f"❌ RDKit无法解析SMILES: {smi}")
            else:
                print(f"✅ RDKit成功解析，原子数: {mol.GetNumAtoms()}")

        # 测试2: BRICS分解
        if mol is not None:
            try:
                substructures = BRICS.BRICSDecompose(mol)
                sub_list = list(substructures)
                print(f"✅ BRICS分解成功，子结构数量: {len(sub_list)}")
                if len(sub_list) == 0:
                    print("⚠️  警告: BRICS返回空列表（分子无法分解）")
                    print(f"   原因: 分子可能没有可断裂的BRICS键")
                else:
                    print(f"   子结构: {sub_list[:3]}{'...' if len(sub_list) > 3 else ''}")
            except Exception as e:
                print(f"❌ BRICS分解失败: {type(e).__name__}: {e}")

        # 测试3: get_substructure函数
        if smi is not None:
            try:
                result = get_substructure(smi)
                print(f"✅ get_substructure()成功，返回{len(result)}个子结构")
                if len(result) == 0:
                    print("⚠️  返回空列表 - 这可能导致后续问题！")
            except Exception as e:
                print(f"❌ get_substructure()失败: {type(e).__name__}: {e}")

    except Exception as e:
        print(f"❌ 未捕获的异常: {type(e).__name__}: {e}")

print("\n" + "=" * 80)
print("测试完成")
print("=" * 80)

# 额外测试：空子结构列表对Dataset的影响
print("\n\n" + "=" * 80)
print("测试空子结构列表对数据处理的影响")
print("=" * 80)

# 模拟一个没有可断裂键的分子
simple_molecules = ["C", "CC", "CCC"]
print(f"\n测试简单烷烃: {simple_molecules}")

subs_list = []
for smi in simple_molecules:
    subs = get_substructure(smi)
    subs_list.append(subs)
    print(f"{smi}: {len(subs)}个子结构 - {subs}")

# 模拟dataset.py中的操作
print("\n尝试合并子结构列表...")
try:
    uni_sub_list = sorted(set().union(*subs_list))
    print(f"✅ 合并成功，唯一子结构数量: {len(uni_sub_list)}")
    print(f"   唯一子结构: {uni_sub_list}")

    if len(uni_sub_list) == 0:
        print("⚠️  警告: 所有分子都无法生成子结构！")
        print("   这会导致sub_gdata_list为空，可能引发后续错误")
except Exception as e:
    print(f"❌ 合并失败: {type(e).__name__}: {e}")

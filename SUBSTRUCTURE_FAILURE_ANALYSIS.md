# MMPK 子结构构建失败处理分析

## 📋 问题概述

在MMPK模型中，子结构构建是通过BRICS（Breaking of Retrosynthetically Interesting Chemical Substructures）算法实现的。本文档分析子结构构建失败时的处理机制。

---

## 🔍 当前实现分析

### 1. 子结构提取函数 (`mmpk/brics.py`)

```python
def get_substructure(smi, decomp='brics') -> list:
    mol = Chem.MolFromSmiles(smi)  # ⚠️ 没有检查mol是否为None

    assert decomp in ['brics', 'recap']

    if decomp == 'brics':
        substructures = BRICS.BRICSDecompose(mol)  # ⚠️ 可能失败
    elif decomp == 'recap':
        recap_tree = Recap.RecapDecompose(mol)
        leaves = recap_tree.GetLeaves()
        substructures = set(leaves.keys())

    return list(substructures)
```

**关键问题**：
- ❌ 没有检查`Chem.MolFromSmiles()`是否返回None
- ❌ 没有try-except错误处理
- ❌ 没有检查返回的子结构列表是否为空

---

## 💥 可能的失败场景

### 场景1: 无效的SMILES字符串

**触发条件**：
```python
get_substructure("INVALID_SMILES")
get_substructure("")
get_substructure("@#$%^")
```

**实际行为**：
```python
mol = Chem.MolFromSmiles("INVALID_SMILES")  # 返回 None
substructures = BRICS.BRICSDecompose(None)  # 💥 抛出异常
```

**错误类型**：`AttributeError` 或 `TypeError`

**影响范围**：
- ✗ 整个Dataset加载失败
- ✗ 训练/预测流程中断
- ✗ 用户收到难以理解的错误信息

---

### 场景2: BRICS分解返回空列表

**触发条件**：
- 简单分子（如：C, CC, CCC）
- 无可断裂键的分子（如：苯环、简单环状结构）
- 单原子分子

**实际行为**：
```python
mol = Chem.MolFromSmiles("CC")  # 乙烷
substructures = BRICS.BRICSDecompose(mol)  # 返回空集合 set()
result = list(substructures)  # []
```

**后续影响** (`mmpk/dataset.py:18-21`)：
```python
subs_list = [get_substructure(smi) for smi in smi_list]
# 如果所有分子都返回空列表: subs_list = [[], [], []]

uni_sub_list = sorted(set().union(*subs_list))
# set().union(*[[], [], []]) = set() -> uni_sub_list = []

self.sub_gdata_list = [get_graph_data(sub) for sub in uni_sub_list]
# self.sub_gdata_list = []  ⚠️ 空列表！
```

**模型前向传播时** (`mmpk/model.py:77-79`)：
```python
sub_embedding = self.sub_encoder(sub_gdata)
# 如果sub_gdata是空的Batch，会发生什么？

sub_embedding, scores = self.cross_attention(mol_embedding, sub_embedding, sub_mask)
# sub_mask全为0，attention无效
```

---

### 场景3: BRICS分解过程中异常

**可能原因**：
- 分子结构异常复杂
- RDKit版本不兼容
- 内存不足

**实际行为**：
```python
# 没有try-except，异常会直接向上传播
BRICS.BRICSDecompose(mol)  # 💥 抛出未捕获异常
```

---

## 📊 代码路径分析

### Dataset初始化流程

```
MMPKDataset.__init__()
  ├─ tokenizer(smi_list)  ✅ 有内部错误处理
  ├─ get_graph_data(smi)  ❌ 无错误处理
  ├─ get_substructure(smi)  ❌ 无错误处理
  │   └─ Chem.MolFromSmiles()  ⚠️ 可能返回None
  │   └─ BRICS.BRICSDecompose()  ⚠️ 可能失败或返回空集
  ├─ set().union(*subs_list)  ⚠️ 可能得到空集
  └─ get_graph_data(sub)  ❌ 无错误处理
```

**失败点**：任何一步失败都会导致整个Dataset加载中断

---

## 🚨 实际影响评估

### 影响1: 用户输入错误SMILES（预测场景）

**场景**：用户通过`predict.py`输入无效SMILES

```bash
Please enter SMILES (separated by commas):
> INVALID_SMILES

# 程序崩溃，显示：
# AttributeError: 'NoneType' object has no attribute 'GetNumAtoms'
```

**用户体验**：❌ 极差，错误信息不友好

---

### 影响2: 训练数据包含问题分子

**场景**：CSV文件中某行SMILES无效或格式错误

```python
# train.py运行到:
train_dataset = MMPKDataset(*train_data)  # 💥 崩溃

# 问题：
# - 无法定位是哪一行数据有问题
# - 需要手动检查整个CSV文件
# - 浪费大量时间
```

---

### 影响3: 所有分子都无子结构

**场景**：数据集只包含非常简单的分子

```python
# 如果所有分子都无法分解：
self.sub_gdata_list = []  # 空列表

# 前向传播时：
sub_gdata = Batch.from_data_list([])  # 空Batch
sub_embedding = self.sub_encoder(sub_gdata)  # 可能返回空tensor或错误
```

**后果**：
- 模型行为不确定
- 可能静默失败（返回错误预测）
- 可能抛出维度不匹配错误

---

## ✅ 建议的解决方案

### 方案1: 添加完整的错误处理（推荐）

```python
def get_substructure(smi, decomp='brics', fallback_to_original=True) -> list:
    """
    提取分子子结构

    Args:
        smi: SMILES字符串
        decomp: 分解方法 ('brics' 或 'recap')
        fallback_to_original: 如果分解失败，是否返回原始分子

    Returns:
        子结构SMILES列表

    Raises:
        ValueError: 如果SMILES无效且fallback_to_original=False
    """
    try:
        # 验证SMILES
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"Invalid SMILES: {smi}")

        # 分解方法验证
        if decomp not in ['brics', 'recap']:
            raise ValueError(f"Unknown decomposition method: {decomp}")

        # 执行分解
        if decomp == 'brics':
            substructures = BRICS.BRICSDecompose(mol)
        else:  # recap
            recap_tree = Recap.RecapDecompose(mol)
            leaves = recap_tree.GetLeaves()
            substructures = set(leaves.keys())

        sub_list = list(substructures)

        # 处理空结果
        if len(sub_list) == 0:
            if fallback_to_original:
                # 降级策略：返回原始分子作为唯一子结构
                return [smi]
            else:
                raise ValueError(
                    f"No substructures found for molecule: {smi}. "
                    f"This molecule may be too simple or have no breakable bonds."
                )

        return sub_list

    except Exception as e:
        # 记录详细错误信息
        import logging
        logging.error(f"Failed to decompose SMILES '{smi}': {type(e).__name__}: {e}")

        if fallback_to_original:
            # 降级策略：返回原始分子
            return [smi]
        else:
            raise ValueError(f"Failed to process SMILES '{smi}': {str(e)}") from e
```

**优点**：
- ✅ 完整的错误处理
- ✅ 友好的错误信息
- ✅ 降级策略（返回原始分子）
- ✅ 日志记录方便调试

---

### 方案2: 在Dataset层面添加验证

```python
class MMPKDataset(Dataset):
    def __init__(self, smi_list, labels, doses, validate=True):
        super().__init__()

        if validate:
            # 预先验证所有SMILES
            valid_indices = []
            invalid_smiles = []

            for idx, smi in enumerate(smi_list):
                mol = Chem.MolFromSmiles(smi)
                if mol is None:
                    invalid_smiles.append((idx, smi))
                else:
                    valid_indices.append(idx)

            if invalid_smiles:
                error_msg = "Found invalid SMILES:\n"
                for idx, smi in invalid_smiles[:5]:  # 只显示前5个
                    error_msg += f"  Index {idx}: {smi}\n"
                if len(invalid_smiles) > 5:
                    error_msg += f"  ... and {len(invalid_smiles)-5} more\n"
                raise ValueError(error_msg)

        # 继续正常的初始化流程...
        self.mol_gdata_list = []
        for smi in tqdm(smi_list, desc='Generating Mol Graph Data'):
            try:
                gdata = get_graph_data(smi)
                self.mol_gdata_list.append(gdata)
            except Exception as e:
                raise ValueError(f"Failed to generate graph for SMILES '{smi}': {e}") from e

        # 子结构生成，使用降级策略
        subs_list = []
        for smi in tqdm(smi_list, desc='Generating Substructure by BRICS'):
            try:
                subs = get_substructure(smi, fallback_to_original=True)
                subs_list.append(subs)
            except Exception as e:
                raise ValueError(f"Failed to get substructures for '{smi}': {e}") from e

        # ... 继续处理
```

---

### 方案3: 添加数据预处理脚本

```python
# utils/validate_data.py
def validate_smiles_file(csv_path, smiles_column='smiles'):
    """
    验证CSV文件中的SMILES
    返回有效和无效的索引
    """
    df = pd.read_csv(csv_path)

    valid_indices = []
    invalid_records = []

    for idx, row in df.iterrows():
        smi = row[smiles_column]
        mol = Chem.MolFromSmiles(smi)

        if mol is None:
            invalid_records.append({
                'index': idx,
                'smiles': smi,
                'reason': 'Invalid SMILES'
            })
        else:
            # 检查是否能生成子结构
            try:
                subs = get_substructure(smi)
                if len(subs) == 0:
                    print(f"Warning: Index {idx}, SMILES '{smi}' has no substructures")
                valid_indices.append(idx)
            except Exception as e:
                invalid_records.append({
                    'index': idx,
                    'smiles': smi,
                    'reason': str(e)
                })

    return valid_indices, invalid_records
```

---

## 📈 RDKit BRICS行为参考

### BRICS返回空集的常见情况

1. **简单烷烃**：`C`, `CC`, `CCC` → 无可断裂键
2. **芳香环**：`c1ccccc1` → 保持完整
3. **小环**：`C1CC1` → 太小无法分解
4. **单原子/小分子**：`[H]`, `O` → 无法分解

### BRICS抛出异常的情况

- 输入为None
- 分子对象损坏
- 极端复杂结构（罕见）

---

## 🎯 推荐行动计划

### 立即修复（Critical）

1. ✅ **在`get_substructure()`中添加None检查**
   ```python
   mol = Chem.MolFromSmiles(smi)
   if mol is None:
       raise ValueError(f"Invalid SMILES: {smi}")
   ```

2. ✅ **添加try-except包装**
   ```python
   try:
       substructures = BRICS.BRICSDecompose(mol)
   except Exception as e:
       raise ValueError(f"BRICS decomposition failed: {e}") from e
   ```

3. ✅ **处理空结果**
   ```python
   sub_list = list(substructures)
   if len(sub_list) == 0:
       return [smi]  # 降级：返回原始分子
   ```

### 短期改进（High Priority）

4. ✅ **在predict.py中添加输入验证**
5. ✅ **在Dataset初始化时预先验证SMILES**
6. ✅ **添加详细的错误日志**

### 长期优化（Medium Priority）

7. ✅ **创建数据验证工具**
8. ✅ **添加单元测试覆盖失败场景**
9. ✅ **在文档中说明SMILES要求**

---

## 📝 总结

### 当前状态：❌ 无错误处理

- SMILES验证：❌ 无
- BRICS失败处理：❌ 无
- 空结果处理：❌ 无
- 错误信息：❌ 不友好
- 降级策略：❌ 无

### 风险评估：🔴 高风险

- 用户输入错误 → 程序崩溃
- 训练数据问题 → 难以定位
- 简单分子 → 行为不确定
- 调试困难 → 浪费时间

### 建议：🚨 高优先级修复

子结构构建是MMPK的核心组件，当前缺乏错误处理会严重影响模型的稳定性和可用性。建议立即实施方案1（完整错误处理）和方案2（Dataset层验证）。

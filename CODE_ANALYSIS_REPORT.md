# MMPK 代码分析报告

## 📋 执行摘要

本报告分析了MMPK（多模态药代动力学预测模型）代码库，识别了**17个关键问题**，包括严重bug、CUDA兼容性问题、代码质量问题和性能优化机会。

---

## 🚨 严重问题（Critical Issues）

### 1. **训练过程中的除零错误风险** - `train.py:38`
**严重程度**: 🔴 高

```python
# 问题代码
batch_loss = sum(batch_loss) / len(batch_loss)
```

**问题描述**:
- 当所有任务的标签都是NaN时，`batch_loss`列表为空
- `len(batch_loss)`为0会导致除零错误
- 会导致训练突然中断

**建议修复**:
```python
if len(batch_loss) > 0:
    batch_loss = sum(batch_loss) / len(batch_loss)
else:
    continue  # 跳过这个batch
```

---

### 2. **路径不一致导致模型保存失败** - `run.sh:10`
**严重程度**: 🔴 高

**问题描述**:
- `run.sh`使用路径 `checkpoint/$FOLDER/`
- 其他所有脚本使用 `checkpoints/$FOLDER/` (有's')
- 导致训练的模型无法被预测和测试脚本找到

**当前代码**:
```bash
MODEL_PATH="checkpoint/$FOLDER/fold_$n_fold.pth"  # ❌ 错误
```

**应该是**:
```bash
MODEL_PATH="checkpoints/$FOLDER/fold_$n_fold.pth"  # ✅ 正确
```

---

### 3. **缺少对无效SMILES的错误处理** - `mmpk/dataset.py`, `mmpk/brics.py`
**严重程度**: 🔴 高

**问题描述**:
- `get_graph_data()`和`get_substructure()`没有处理无效SMILES
- 会导致整个数据集加载失败
- 用户输入错误SMILES时没有友好的错误提示

**建议修复**:
```python
def get_substructure(smi, decomp='brics') -> list:
    try:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"Invalid SMILES: {smi}")
        # ... rest of code
    except Exception as e:
        raise ValueError(f"Failed to process SMILES '{smi}': {str(e)}")
```

---

## ⚠️ CUDA和内存问题

### 4. **固定批处理大小不适应不同GPU**
**严重程度**: 🟡 中

**问题描述**:
- 批处理大小固定为32
- 在低显存GPU上可能导致OOM（内存不足）
- 在高性能GPU上无法充分利用显存

**建议**:
- 添加自动批处理大小调整
- 或者在文档中说明最小GPU显存要求

---

### 5. **预测时加载多个模型导致显存占用过高** - `predict.py:140-145`
**严重程度**: 🟡 中

**问题描述**:
- 循环加载10个模型到GPU
- 每个模型占用约500MB-1GB显存
- 可能导致显存不足

**建议修复**:
```python
for fold in range(1, 11):
    model = MMPKPredictor(args, num_tasks=num_tasks)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)

    preds, att_info = test(model, loader, device)

    # 释放显存
    del model
    torch.cuda.empty_cache()
```

---

### 6. **缺少混合精度训练支持**
**严重程度**: 🟢 低

**问题描述**:
- 没有使用AMP (Automatic Mixed Precision)
- 错过了2倍训练速度提升和显存节省的机会

**建议**: 添加`torch.cuda.amp.autocast()`支持

---

## 🔧 依赖和环境问题

### 7. **environment.yml缺少PyTorch依赖**
**严重程度**: 🟡 中

**问题描述**:
- README要求单独安装PyTorch (CUDA 11.8)
- 但environment.yml中没有说明
- 新用户可能先安装环境后忘记安装PyTorch

**建议**: 在environment.yml中添加注释说明PyTorch安装步骤

---

### 8. **硬编码的模型路径** - `mmpk/model.py:68, 52`
**严重程度**: 🟡 中

**问题代码**:
```python
self.chemberta = RobertaModel.from_pretrained('ChemBERTa/ChemBERTa-77M-MTR')
tokenizer = RobertaTokenizer.from_pretrained('ChemBERTa/ChemBERTa-77M-MTR')
```

**问题描述**:
- 硬编码的相对路径，假设特定目录结构
- 如果路径不存在会导致失败
- 不灵活，无法使用其他预训练模型

**建议修复**:
```python
# 在config.py中添加
parser.add_argument('--chemberta_path', type=str,
                    default='ChemBERTa/ChemBERTa-77M-MTR')

# 在model.py中使用
self.chemberta = RobertaModel.from_pretrained(args.chemberta_path)
```

---

### 9. **Transformers版本可能过旧** - `environment.yml:117`
**严重程度**: 🟢 低

**当前版本**: transformers==4.38.2 (2024年2月)
**最新版本**: 4.46+ (2025年)

**建议**: 测试与最新版本的兼容性

---

## 💻 代码质量问题

### 10. **缺少类型注解**
**严重程度**: 🟢 低

**问题描述**:
- 整个代码库几乎没有类型注解
- 降低代码可维护性
- 增加IDE支持难度

**示例修复**:
```python
def train(model: nn.Module,
          loader: DataLoader,
          optimizer: optim.Optimizer,
          criterion: nn.Module,
          device: torch.device,
          num_tasks: int) -> float:
```

---

### 11. **缺少输入验证** - `predict.py`, `dataloader.py`
**严重程度**: 🟡 中

**问题示例**:
- 剂量可以为负数或零
- SMILES长度没有限制
- 没有检查CSV文件格式

**建议添加**:
```python
if any(d <= 0 for d in doses):
    raise ValueError("Dose must be positive")
```

---

### 12. **魔法数字未定义为常量**
**严重程度**: 🟢 低

**示例**:
- `mmpk/dataset.py:78`: 体重假设 `70kg`
- `utils/metrics.py:8`: 最大生物利用度 `130`
- `mmpk/model.py:70`: ChemBERTa输出维度 `384`

**建议**: 将这些定义为命名常量

---

## 🐛 潜在Bug

### 13. **CrossAttention输出维度注释不准确** - `mmpk/model.py:79`
**严重程度**: 🟢 低

**问题代码**:
```python
sub_embedding, scores = self.cross_attention(mol_embedding, sub_embedding, sub_mask)
# (batch_size, num_subs)  # ❌ 注释错误
```

**实际维度**:
- `sub_embedding`: `(batch_size, d_model)`
- `scores`: `(batch_size, num_subs)`

**注释应该修正为两行分别说明**

---

### 14. **batch_loss检查逻辑可能有误** - `train.py:41`
**严重程度**: 🟡 中

**问题代码**:
```python
if batch_loss > 1e-9:  # ❌ batch_loss是Tensor还是float?
```

**问题描述**:
- 不清楚这里`batch_loss`的类型
- 可能导致类型错误

**建议修复**:
```python
if isinstance(batch_loss, torch.Tensor) and batch_loss.item() > 0:
    batch_loss.backward()
```

---

## 🚀 性能优化建议

### 15. **重复生成图数据，缺少缓存**
**严重程度**: 🟡 中

**问题描述**:
- `MMPKDataset.__init__`每次都重新生成图数据
- 对于同一数据集的多次训练，浪费大量时间

**建议**: 实现图数据缓存机制

---

### 16. **SubGraph在每个batch中重复加载** - `dataloader.py:37`
**严重程度**: 🟡 中

**问题代码**:
```python
sub_gdata = Batch.from_data_list(dataset.sub_gdata_list)  # 每个batch都执行
```

**问题描述**:
- 子结构图数据在每个batch中都重新batch化
- 这个操作可以提前完成

**建议**: 在Dataset初始化时预先batch化

---

### 17. **缺少数据预取和并行加载**
**严重程度**: 🟢 低

**建议**:
```python
train_loader = DataLoader(
    train_dataset,
    batch_size=args.batch_size,
    shuffle=True,
    num_workers=4,  # 添加多进程加载
    pin_memory=True,  # 添加pin memory加速GPU传输
    collate_fn=lambda batch: mmpk_collate_fn(batch, train_dataset)
)
```

---

## 📝 文档和可用性问题

### 18. **70kg体重假设未在文档中说明** - `mmpk/dataset.py:78`
**严重程度**: 🟡 中

**问题描述**:
- mg转mg/kg使用70kg假设
- 这对预测准确性有重要影响
- 用户可能不知道这个假设

**建议**: 在README和代码注释中明确说明

---

## ✅ 优先修复建议

### 立即修复（高优先级）:
1. ✅ 修复`run.sh`中的路径不一致问题
2. ✅ 添加batch_loss空列表检查
3. ✅ 添加无效SMILES的错误处理
4. ✅ 添加输入验证（剂量、SMILES）

### 短期修复（中优先级）:
5. ✅ 修复模型路径硬编码问题
6. ✅ 添加显存管理（模型清理）
7. ✅ 在文档中说明体重假设

### 长期优化（低优先级）:
8. ✅ 添加类型注解
9. ✅ 实现图数据缓存
10. ✅ 添加混合精度训练支持
11. ✅ 添加自动批处理大小调整

---

## 🔍 测试建议

建议添加以下测试：

1. **单元测试**:
   - 测试无效SMILES输入
   - 测试空batch处理
   - 测试各种剂量单位转换

2. **集成测试**:
   - 测试完整的训练-预测流程
   - 测试10-fold交叉验证

3. **压力测试**:
   - 测试大batch size的显存使用
   - 测试长SMILES序列

---

## 📊 总结

| 类别 | 数量 | 严重程度分布 |
|------|------|-------------|
| 严重Bug | 3 | 🔴🔴🔴 |
| CUDA/内存问题 | 3 | 🟡🟡🟢 |
| 依赖问题 | 3 | 🟡🟡🟢 |
| 代码质量 | 3 | 🟡🟢🟢 |
| 潜在Bug | 2 | 🟡🟢 |
| 性能优化 | 3 | 🟡🟡🟢 |

**总计**: 17个问题

**建议**: 优先修复3个严重问题和5个中等问题，确保代码的稳定性和可靠性。

# MediX Agent Swarm Evaluation Report

Generated at: 2026-06-12T23:14:50
Python executable: `H:\Python3.10\Anaconda\envs\medix-swarm\python.exe`
LLM model: ``

## Summary

### Retrieval
```json
{
  "top3_type_hit": {
    "total": 30,
    "passed": 30,
    "failed": 0,
    "rate": 1.0
  },
  "top3_keyword_hit": {
    "total": 30,
    "passed": 30,
    "failed": 0,
    "rate": 1.0
  },
  "combined_top3_hit": {
    "total": 30,
    "passed": 30,
    "failed": 0,
    "rate": 1.0
  }
}
```

## Sample Cases

### Retrieval
- `retrieval_001` passed=True
  - top hit: type=lifestyle score=0.8407 preview=高血压生活方式建议

一、饮食建议

1. 低盐饮食
   - 每日钠摄入<2g，约5g食盐
   - 避免高盐食品：腌制品、酱菜、加工肉类

2. 增加钾摄入
   - 富钾食物：香蕉、土豆、豆类
   - 每日推荐：3500-5000m
- `retrieval_002` passed=True
  - top hit: type=clinical_guideline score=0.7754 preview=：减重5-10%

三、生活方式干预

1. 医学营养治疗（MNT）

总能量：
- 超重/肥胖：每日减少500-750kcal
- 正常体重：维持能量平衡

碳水化合物：
- 占总能量45-60%
- 优先选择低GI食物（全谷物、豆类、蔬
- `retrieval_003` passed=True
  - top hit: type=lifestyle score=0.8111 preview=感冒生活方式建议

一、饮食建议

1. 多喝水
   - 每日饮水量：2000-2500ml
   - 温开水为主
   - 有助于稀释痰液、促进代谢

2. 清淡饮食
   - 多吃新鲜蔬菜水果
   - 补充维生素C（柑橘类、猕猴桃）
- `retrieval_004` passed=True
  - top hit: type=lifestyle score=0.7033 preview=-10小时/天

2. 睡眠质量改善
   - 保持规律作息：固定入睡和起床时间
   - 营造良好睡眠环境：安静、黑暗、温度适宜（18-22°C）
   - 睡前放松：避免剧烈运动、电子设备、咖啡因
   - 避免午睡过长：控制在30分钟
- `retrieval_005` passed=True
  - top hit: type=disease_classification score=0.6687 preview=循环系统疾病 ICD-10 编码

第九章（I00-I99）循环系统疾病

一、高血压

疾病名称：高血压
ICD-10编码：I10
完整名称：原发性（essential）高血压
疾病分类：循环系统疾病
所属章节：第九章（I00-I99）


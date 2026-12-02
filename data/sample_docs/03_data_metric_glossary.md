# 企业业务数据指标与问数口径说明（编号：DATA-METRIC-02）

## 1. 核心表结构与指标定义
- **员工绩效加权平均分**：关联 `employees` 与 `project_scores` 表，按 `SUM(score * weight) / SUM(weight)` 计算，严禁直接对不同权重项目取简单算术平均。
- **有效订单总额**：统计 `orders` 表中状态为 `completed` 的记录，汇总 `amount` 字段，排除 `cancelled` 与 `refunded` 状态。
- **部门人力成本统计**：按 `departments.dept_name` 分组汇总在职员工基础月薪与绩效奖金。

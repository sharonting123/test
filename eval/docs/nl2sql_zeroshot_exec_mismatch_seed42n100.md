# NL2SQL Zeroshot：能执行但结果不一致（seed42n100）

来源：`results/by_model/qwen3-8b-instruct/seed42n100/20260405_094610.json`
条件：`valid=true` 且 `pred_exec_error` 为空 且 `exec_acc=false`。共 **26** 条。

机器可读完整字段见：`results/by_model/qwen3-8b-instruct/seed42n100/nl2sql_zeroshot_exec_mismatch.json`。

## [2] 中标金额排名前3的项目信息

**金标 SQL**

```sql
SELECT project_no, winner, bid_amount FROM shggzy_bid_result ORDER BY bid_amount DESC LIMIT 3;
```

**预测 SQL**

```sql
SELECT title, project_no, bid_amount, winner FROM shggzy_bid_result ORDER BY bid_amount DESC LIMIT 3;
```

---

## [7] 各采购方式的中标总金额分别是多少？

**金标 SQL**

```sql
SELECT CASE WHEN bid_content LIKE '%单一来源%' THEN '单一来源采购' WHEN bid_content LIKE '%竞争性谈判%' THEN '竞争性谈判' WHEN bid_content LIKE '%竞争性磋商%' THEN '竞争性磋商' WHEN bid_content LIKE '%公开招标%' THEN '公开招标' WHEN bid_content LIKE '%询价%' THEN '询价' ELSE '其他' END AS purchase_method, SUM(bid_amount) AS total FROM shggzy_bid_result GROUP BY CASE WHEN bid_content LIKE '%单一来源%' THEN '单一来源采购' WHEN bid_content LIKE '%竞争性谈判%' THEN '竞争性谈判' WHEN bid_content LIKE '%竞争性磋商%' THEN '竞争性磋商' WHEN bid_content LIKE '%公开招标%' THEN '公开招标' WHEN bid_content LIKE '%询价%' THEN '询价' ELSE '其他' END ORDER BY total DESC;
```

**预测 SQL**

```sql
SELECT 
    REGEXP_SUBSTR(bid_content, '公开招标|邀请招标|竞争性谈判|单一来源|询价|竞争性磋商') AS purchase_method,
    SUM(bid_amount) AS total_amount
FROM shggzy_bid_result
GROUP BY purchase_method;
```

---

## [8] 最近28天内公示的中标记录

**金标 SQL**

```sql
SELECT project_no, winner, publish_date FROM shggzy_bid_result WHERE publish_date >= DATE_SUB(CURDATE(), INTERVAL 28 DAY) ORDER BY publish_date DESC;
```

**预测 SQL**

```sql
SELECT id, title, project_no, publish_date, winner, bid_amount 
FROM shggzy_bid_result 
WHERE publish_date >= DATE_SUB(CURDATE(), INTERVAL 28 DAY);
```

---

## [9] 2026年每个月的中标项目数量统计

**金标 SQL**

```sql
SELECT DATE_FORMAT(publish_date, '%Y-%m') AS month, COUNT(*) AS cnt FROM shggzy_bid_result WHERE YEAR(publish_date)=2026 GROUP BY DATE_FORMAT(publish_date, '%Y-%m') ORDER BY month;
```

**预测 SQL**

```sql
SELECT COUNT(id) AS monthly_count
FROM shggzy_bid_result
WHERE DATE_FORMAT(publish_date, '%Y') = '2026'
GROUP BY DATE_FORMAT(publish_date, '%Y-%m')
ORDER BY DATE_FORMAT(publish_date, '%Y-%m');
```

---

## [26] 各采购方式的中标总金额分别是多少？

**金标 SQL**

```sql
SELECT CASE WHEN bid_content LIKE '%单一来源%' THEN '单一来源采购' WHEN bid_content LIKE '%竞争性谈判%' THEN '竞争性谈判' WHEN bid_content LIKE '%竞争性磋商%' THEN '竞争性磋商' WHEN bid_content LIKE '%公开招标%' THEN '公开招标' WHEN bid_content LIKE '%询价%' THEN '询价' ELSE '其他' END AS purchase_method, SUM(bid_amount) AS total FROM shggzy_bid_result GROUP BY CASE WHEN bid_content LIKE '%单一来源%' THEN '单一来源采购' WHEN bid_content LIKE '%竞争性谈判%' THEN '竞争性谈判' WHEN bid_content LIKE '%竞争性磋商%' THEN '竞争性磋商' WHEN bid_content LIKE '%公开招标%' THEN '公开招标' WHEN bid_content LIKE '%询价%' THEN '询价' ELSE '其他' END ORDER BY total DESC;
```

**预测 SQL**

```sql
SELECT 
    CASE 
        WHEN bid_content LIKE '%公开招标%' THEN '公开招标'
        WHEN bid_content LIKE '%邀请招标%' THEN '邀请招标'
        WHEN bid_content LIKE '%竞争性谈判%' THEN '竞争性谈判'
        ELSE '其他'
    END AS 采购方式,
    SUM(bid_amount) AS 总金额
FROM shggzy_bid_result
GROUP BY 采购方式;
```

---

## [30] 2026年每个月的中标项目数量统计

**金标 SQL**

```sql
SELECT DATE_FORMAT(publish_date, '%Y-%m') AS month, COUNT(*) AS cnt FROM shggzy_bid_result WHERE YEAR(publish_date)=2026 GROUP BY DATE_FORMAT(publish_date, '%Y-%m') ORDER BY month;
```

**预测 SQL**

```sql
SELECT COUNT(id) AS monthly_count
FROM shggzy_bid_result
WHERE DATE_FORMAT(publish_date, '%Y') = '2026'
GROUP BY DATE_FORMAT(publish_date, '%Y-%m')
ORDER BY DATE_FORMAT(publish_date, '%Y-%m');
```

---

## [31] 最近28天内公示的中标记录

**金标 SQL**

```sql
SELECT project_no, winner, publish_date FROM shggzy_bid_result WHERE publish_date >= DATE_SUB(CURDATE(), INTERVAL 28 DAY) ORDER BY publish_date DESC;
```

**预测 SQL**

```sql
SELECT * FROM shggzy_bid_result WHERE publish_date >= CURDATE() - INTERVAL 28 DAY;
```

---

## [36] 最近42天内公示的中标记录

**金标 SQL**

```sql
SELECT project_no, winner, publish_date FROM shggzy_bid_result WHERE publish_date >= DATE_SUB(CURDATE(), INTERVAL 42 DAY) ORDER BY publish_date DESC;
```

**预测 SQL**

```sql
SELECT * FROM shggzy_bid_result WHERE DATE_FORMAT(publish_date, '%Y-%m-%d') >= DATE_FORMAT(DATE_SUB(CURDATE(), INTERVAL 42 DAY), '%Y-%m-%d');
```

---

## [46] 中标金额在200万以上且采购方式为单一来源采购的项目有哪些？

**金标 SQL**

```sql
SELECT project_no, bid_amount FROM shggzy_bid_result WHERE bid_amount > 2000000 AND bid_content LIKE '%单一来源采购%';
```

**预测 SQL**

```sql
SELECT id, title, project_no, bid_amount, bid_content 
FROM shggzy_bid_result 
WHERE bid_amount > 2000000 
AND bid_content LIKE '%单一来源采购%' 
ORDER BY publish_date DESC;
```

---

## [48] 中标金额在200万以上且采购方式为单一来源采购的项目有哪些？

**金标 SQL**

```sql
SELECT project_no, bid_amount FROM shggzy_bid_result WHERE bid_amount > 2000000 AND bid_content LIKE '%单一来源采购%';
```

**预测 SQL**

```sql
SELECT id, title, project_no, bid_amount, bid_content 
FROM shggzy_bid_result 
WHERE bid_amount > 2000000 
AND bid_content LIKE '%单一来源采购%' 
ORDER BY publish_date DESC;
```

---

## [51] 最近21天内公示的中标记录

**金标 SQL**

```sql
SELECT project_no, winner, publish_date FROM shggzy_bid_result WHERE publish_date >= DATE_SUB(CURDATE(), INTERVAL 21 DAY) ORDER BY publish_date DESC;
```

**预测 SQL**

```sql
SELECT * FROM shggzy_bid_result WHERE publish_date >= CURDATE() - INTERVAL 21 DAY;
```

---

## [53] 最近42天内公示的中标记录

**金标 SQL**

```sql
SELECT project_no, winner, publish_date FROM shggzy_bid_result WHERE publish_date >= DATE_SUB(CURDATE(), INTERVAL 42 DAY) ORDER BY publish_date DESC;
```

**预测 SQL**

```sql
SELECT * FROM shggzy_bid_result WHERE DATE_FORMAT(publish_date, '%Y-%m-%d') >= DATE_FORMAT(DATE_SUB(CURDATE(), INTERVAL 42 DAY), '%Y-%m-%d');
```

---

## [55] 中标金额在500万以上且采购方式为单一来源采购的项目有哪些？

**金标 SQL**

```sql
SELECT project_no, bid_amount FROM shggzy_bid_result WHERE bid_amount > 5000000 AND bid_content LIKE '%单一来源采购%';
```

**预测 SQL**

```sql
SELECT id, project_no, title, bid_amount 
FROM shggzy_bid_result 
WHERE bid_amount > 5000000 
AND bid_content LIKE '%单一来源采购%' 
ORDER BY publish_date DESC;
```

---

## [56] 中标金额排名前5的项目信息

**金标 SQL**

```sql
SELECT project_no, winner, bid_amount FROM shggzy_bid_result ORDER BY bid_amount DESC LIMIT 5;
```

**预测 SQL**

```sql
SELECT id, title, project_no, publish_date, bidder, winner, bid_amount 
FROM shggzy_bid_result 
ORDER BY bid_amount DESC 
LIMIT 5;
```

---

## [59] 各采购方式的中标总金额分别是多少？

**金标 SQL**

```sql
SELECT CASE WHEN bid_content LIKE '%单一来源%' THEN '单一来源采购' WHEN bid_content LIKE '%竞争性谈判%' THEN '竞争性谈判' WHEN bid_content LIKE '%竞争性磋商%' THEN '竞争性磋商' WHEN bid_content LIKE '%公开招标%' THEN '公开招标' WHEN bid_content LIKE '%询价%' THEN '询价' ELSE '其他' END AS purchase_method, SUM(bid_amount) AS total FROM shggzy_bid_result GROUP BY CASE WHEN bid_content LIKE '%单一来源%' THEN '单一来源采购' WHEN bid_content LIKE '%竞争性谈判%' THEN '竞争性谈判' WHEN bid_content LIKE '%竞争性磋商%' THEN '竞争性磋商' WHEN bid_content LIKE '%公开招标%' THEN '公开招标' WHEN bid_content LIKE '%询价%' THEN '询价' ELSE '其他' END ORDER BY total DESC;
```

**预测 SQL**

```sql
SELECT 
    REGEXP_SUBSTR(bid_content, '公开招标|邀请招标|竞争性谈判|单一来源|询价|竞争性磋商') AS purchase_method,
    SUM(bid_amount) AS total_amount
FROM shggzy_bid_result
GROUP BY purchase_method;
```

---

## [61] 某政府采购代理机构在2027年代理了多少个项目？

**金标 SQL**

```sql
SELECT COUNT(*) FROM shggzy_bid_result WHERE agency LIKE '%某政府采购代理机构%' AND YEAR(publish_date)=2027;
```

**预测 SQL**

```sql
SELECT agency, COUNT(*) AS count FROM shggzy_bid_result WHERE YEAR(publish_date) = 2027 GROUP BY agency;
```

---

## [70] 2026年每个月的中标项目数量统计

**金标 SQL**

```sql
SELECT DATE_FORMAT(publish_date, '%Y-%m') AS month, COUNT(*) AS cnt FROM shggzy_bid_result WHERE YEAR(publish_date)=2026 GROUP BY DATE_FORMAT(publish_date, '%Y-%m') ORDER BY month;
```

**预测 SQL**

```sql
SELECT COUNT(id) AS monthly_count
FROM shggzy_bid_result
WHERE DATE_FORMAT(publish_date, '%Y') = '2026'
GROUP BY DATE_FORMAT(publish_date, '%Y-%m')
ORDER BY DATE_FORMAT(publish_date, '%Y-%m');
```

---

## [74] 中标金额排名前1的项目信息

**金标 SQL**

```sql
SELECT project_no, winner, bid_amount FROM shggzy_bid_result ORDER BY bid_amount DESC LIMIT 1;
```

**预测 SQL**

```sql
SELECT * FROM shggzy_bid_result ORDER BY bid_amount DESC LIMIT 1;
```

---

## [77] 各采购方式的中标总金额分别是多少？

**金标 SQL**

```sql
SELECT CASE WHEN bid_content LIKE '%单一来源%' THEN '单一来源采购' WHEN bid_content LIKE '%竞争性谈判%' THEN '竞争性谈判' WHEN bid_content LIKE '%竞争性磋商%' THEN '竞争性磋商' WHEN bid_content LIKE '%公开招标%' THEN '公开招标' WHEN bid_content LIKE '%询价%' THEN '询价' ELSE '其他' END AS purchase_method, SUM(bid_amount) AS total FROM shggzy_bid_result GROUP BY CASE WHEN bid_content LIKE '%单一来源%' THEN '单一来源采购' WHEN bid_content LIKE '%竞争性谈判%' THEN '竞争性谈判' WHEN bid_content LIKE '%竞争性磋商%' THEN '竞争性磋商' WHEN bid_content LIKE '%公开招标%' THEN '公开招标' WHEN bid_content LIKE '%询价%' THEN '询价' ELSE '其他' END ORDER BY total DESC;
```

**预测 SQL**

```sql
SELECT 
    CASE 
        WHEN bid_content LIKE '%公开招标%' THEN '公开招标'
        WHEN bid_content LIKE '%邀请招标%' THEN '邀请招标'
        WHEN bid_content LIKE '%竞争性谈判%' THEN '竞争性谈判'
        ELSE '其他'
    END AS 采购方式,
    SUM(bid_amount) AS 总金额
FROM shggzy_bid_result
GROUP BY 采购方式;
```

---

## [82] 2026年每个月的中标项目数量统计

**金标 SQL**

```sql
SELECT DATE_FORMAT(publish_date, '%Y-%m') AS month, COUNT(*) AS cnt FROM shggzy_bid_result WHERE YEAR(publish_date)=2026 GROUP BY DATE_FORMAT(publish_date, '%Y-%m') ORDER BY month;
```

**预测 SQL**

```sql
SELECT COUNT(id) AS monthly_count
FROM shggzy_bid_result
WHERE DATE_FORMAT(publish_date, '%Y') = '2026'
GROUP BY DATE_FORMAT(publish_date, '%Y-%m')
ORDER BY DATE_FORMAT(publish_date, '%Y-%m');
```

---

## [86] 中标金额排名前3的项目信息

**金标 SQL**

```sql
SELECT project_no, winner, bid_amount FROM shggzy_bid_result ORDER BY bid_amount DESC LIMIT 3;
```

**预测 SQL**

```sql
SELECT id, title, project_no, bid_amount 
FROM shggzy_bid_result 
ORDER BY bid_amount DESC 
LIMIT 3;
```

---

## [87] 最近28天内公示的中标记录

**金标 SQL**

```sql
SELECT project_no, winner, publish_date FROM shggzy_bid_result WHERE publish_date >= DATE_SUB(CURDATE(), INTERVAL 28 DAY) ORDER BY publish_date DESC;
```

**预测 SQL**

```sql
SELECT id, title, project_no, publish_date, winner, bid_amount 
FROM shggzy_bid_result 
WHERE publish_date >= DATE_SUB(CURDATE(), INTERVAL 28 DAY);
```

---

## [92] 各采购方式的中标总金额分别是多少？

**金标 SQL**

```sql
SELECT CASE WHEN bid_content LIKE '%单一来源%' THEN '单一来源采购' WHEN bid_content LIKE '%竞争性谈判%' THEN '竞争性谈判' WHEN bid_content LIKE '%竞争性磋商%' THEN '竞争性磋商' WHEN bid_content LIKE '%公开招标%' THEN '公开招标' WHEN bid_content LIKE '%询价%' THEN '询价' ELSE '其他' END AS purchase_method, SUM(bid_amount) AS total FROM shggzy_bid_result GROUP BY CASE WHEN bid_content LIKE '%单一来源%' THEN '单一来源采购' WHEN bid_content LIKE '%竞争性谈判%' THEN '竞争性谈判' WHEN bid_content LIKE '%竞争性磋商%' THEN '竞争性磋商' WHEN bid_content LIKE '%公开招标%' THEN '公开招标' WHEN bid_content LIKE '%询价%' THEN '询价' ELSE '其他' END ORDER BY total DESC;
```

**预测 SQL**

```sql
SELECT 
    REGEXP_SUBSTR(bid_content, '公开招标|邀请招标|竞争性谈判|单一来源|询价|竞争性磋商') AS purchase_method,
    SUM(bid_amount) AS total_amount
FROM shggzy_bid_result
GROUP BY purchase_method;
```

---

## [93] 最近21天内公示的中标记录

**金标 SQL**

```sql
SELECT project_no, winner, publish_date FROM shggzy_bid_result WHERE publish_date >= DATE_SUB(CURDATE(), INTERVAL 21 DAY) ORDER BY publish_date DESC;
```

**预测 SQL**

```sql
SELECT * FROM shggzy_bid_result WHERE publish_date >= CURDATE() - INTERVAL 21 DAY;
```

---

## [94] 中标金额排名前10的项目信息

**金标 SQL**

```sql
SELECT project_no, winner, bid_amount FROM shggzy_bid_result ORDER BY bid_amount DESC LIMIT 10;
```

**预测 SQL**

```sql
SELECT * FROM shggzy_bid_result ORDER BY bid_amount DESC LIMIT 10;
```

---

## [99] 最近35天内公示的中标记录

**金标 SQL**

```sql
SELECT project_no, winner, publish_date FROM shggzy_bid_result WHERE publish_date >= DATE_SUB(CURDATE(), INTERVAL 35 DAY) ORDER BY publish_date DESC;
```

**预测 SQL**

```sql
SELECT * FROM shggzy_bid_result WHERE publish_date >= DATE_SUB(CURDATE(), INTERVAL 35 DAY);
```

---

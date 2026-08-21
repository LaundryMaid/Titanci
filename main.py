import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score

# 1. 加载数据
train = pd.read_csv('data/train.csv')
test = pd.read_csv('data/test.csv')

# 2. 合并以便统一处理（保留训练集长度用于后续切分）
train_len = len(train)
data = pd.concat([train, test], ignore_index=True, sort=False)

# 3. 特征工程
# 3.1 从 Name 提取称呼并映射为常见类别
title_map = {
    'Mr': 1, 'Miss': 2, 'Mrs': 3, 'Master': 4,
    'Dr': 5, 'Rev': 6, 'Col': 7, 'Major': 7, 'Capt': 7,
    'Mlle': 2, 'Mme': 3, 'Don': 8, 'Dona': 8,
    'Lady': 8, 'Sir': 8, 'the Countess': 8, 'Jonkheer': 8,
}
data['Title'] = (
    data['Name'].str.extract(r',\s*([^\.]+)\.', expand=False)
    .str.strip().map(title_map).fillna(0).astype(int)
)

# 3.2 家庭相关特征
data['FamilySize'] = data['SibSp'] + data['Parch'] + 1
data['IsAlone'] = (data['FamilySize'] == 1).astype(int)

# 3.3 船舱首字母（缺失记为 U）
data['CabinLetter'] = data['Cabin'].str[0].fillna('U')

# 3.4 缺失值填补
data['Age'] = data['Age'].fillna(data['Age'].median())
data['Fare'] = data['Fare'].fillna(data['Fare'].median())
data['Embarked'] = data['Embarked'].fillna(data['Embarked'].mode()[0])

# 3.5 类别特征编码
data['Sex'] = data['Sex'].map({'male': 0, 'female': 1})
data['Embarked'] = data['Embarked'].astype('category').cat.codes
data['CabinLetter'] = data['CabinLetter'].astype('category').cat.codes

# 4. 选取特征列（排除 PassengerId / Name / Ticket / Cabin 原始列）
features = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare',
            'Embarked', 'Title', 'FamilySize', 'IsAlone', 'CabinLetter']
X = data[features]
X_train, X_test = X[:train_len], X[train_len:]
y_train = train['Survived']

# 5. 训练随机森林 + 交叉验证评估
model = RandomForestClassifier(n_estimators=100, random_state=42)
scores = cross_val_score(model, X_train, y_train, cv=5)
print(f'交叉验证准确率: {scores.mean():.4f} (+/- {scores.std():.4f})')

model.fit(X_train, y_train)

# 6. 预测并生成提交文件
submission = pd.DataFrame({
    'PassengerId': test['PassengerId'],
    'Survived': model.predict(X_test),
})
submission.to_csv('submission.csv', index=False)
print('预测完成，结果已保存为 submission.csv')

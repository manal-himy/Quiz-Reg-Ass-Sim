import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics.pairwise import cosine_similarity
from mlxtend.frequent_patterns import apriori, association_rules

# =====================
# 1. إنشاء بيانات الطلاب
# =====================

# جدول الطلاب (العمر، ساعات المذاكرة، والدرجة في الرياضيات)
students = pd.DataFrame({
    'student_id': [1, 2, 3, 4, 5],
    'age': [15, 16, 15, 17, 16],
    'study_hours': [5, 3, 6, 2, 4],
    'grade': [80, 60, 85, 50, 70]
})

# جدول الأنشطة (الطالب والأنشطة)
activities = pd.DataFrame({
    'student_id': [1, 2, 3, 4, 5],
    'activities': [
        ['Football', 'Music'],
        ['Music', 'Chess'],
        ['Football', 'Chess'],
        ['Art'],
        ['Football', 'Music', 'Art']
    ]
})

# جدول الدرجات في المواد المختلفة
scores = pd.DataFrame({
    'student_id': [1,1,1,2,2,2,3,3,3,4,4,4,5,5,5],
    'subject': ['Math','Science','English']*5,
    'score': [80, 75, 70,
              60, 65, 55,
              85, 80, 90,
              50, 55, 45,
              70, 72, 68]
})

# =====================
# 2. Regression (التنبؤ)
# =====================

X = students[['age', 'study_hours']]  # الخصائص
y = students['grade']  # الهدف

model = LinearRegression()
model.fit(X, y)

# التنبؤ بدرجة طالب جديد
new_student = pd.DataFrame({'age':[16], 'study_hours':[5]})
predicted_grade = model.predict(new_student)[0]
print("\n🔹 [Regression] التنبؤ بدرجة طالب عمره 16 سنة يذاكر 5 ساعات:", round(predicted_grade,2))

# =====================
# 3. Association (قواعد الارتباط)
# =====================

# تحويل قائمة الأنشطة إلى شكل one-hot encoding
all_activities = pd.DataFrame(activities['activities'].apply(lambda x: pd.Series(1, index=x))).fillna(0)

# تطبيق Apriori
frequent_items = apriori(all_activities, min_support=0.3, use_colnames=True)
rules = association_rules(frequent_items, metric="lift", min_threshold=1)

print("\n🔹 [Association] بعض قواعد الارتباط بين الأنشطة:")
print(rules[['antecedents','consequents','support','confidence','lift']])

# =====================
# 4. Similarity (التشابه)
# =====================

# تحويل جدول الدرجات إلى شكل مصفوفة (طلاب × مواد)
scores_matrix = scores.pivot(index='student_id', columns='subject', values='score').fillna(0)

# حساب Cosine Similarity
similarity_matrix = cosine_similarity(scores_matrix)

# تحويل إلى DataFrame لسهولة القراءة
similarity_df = pd.DataFrame(similarity_matrix, index=scores_matrix.index, columns=scores_matrix.index)

print("\n🔹 [Similarity] مصفوفة التشابه بين الطلاب (1 يعني تشابه كامل):")
print(similarity_df)

# استخراج أكثر طالبين متشابهين
np.fill_diagonal(similarity_matrix, 0)  # إزالة القيم الذاتية (الطالب مع نفسه)
most_similar = np.unravel_index(similarity_matrix.argmax(), similarity_matrix.shape)
print("\n✨ أكثر طالبين متشابهين في الأداء الأكاديمي هما:", most_similar[0]+1, "و", most_similar[1]+1)

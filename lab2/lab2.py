"""
Простий тест логістичної регресії
Використовуйте для швидкої перевірки працездатності
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

print("🚀 Швидкий тест логістичної регресії\n")

# ============================================================================
# 1. Завантаження даних
# ============================================================================
print("📂 Завантаження даних...")
try:
    df = pd.read_csv("/kaggle/input/healthcare-dataset/healthcare_dataset.csv")
    df.head().T
    print(f"✓ Датасет завантажено: {df.shape[0]} рядків, {df.shape[1]} стовпців\n")
except FileNotFoundError:
    print("❌ Файл healthcare_dataset.csv не знайдено!")
    print("Завантажте його з: https://www.kaggle.com/datasets/prasad22/healthcare-dataset")
    exit(1)

# ============================================================================
# 2. Підготовка даних
# ============================================================================
print("🔧 Підготовка даних...")

# Бінарна цільова змінна
df['Test_Result_Normal'] = (df['Test Results'] == 'Normal').astype(int)
print(f"Розподіл класів:")
print(f"  Normal (1):     {np.sum(df['Test_Result_Normal'] == 1)} "
      f"({np.mean(df['Test_Result_Normal'])*100:.1f}%)")
print(f"  Abnormal (0):   {np.sum(df['Test_Result_Normal'] == 0)} "
      f"({(1-np.mean(df['Test_Result_Normal']))*100:.1f}%)\n")

# Видалення непотрібних колонок
columns_to_drop = ['Name', 'Date of Admission', 'Doctor', 'Hospital', 
                   'Room Number', 'Discharge Date', 'Test Results']
df_processed = df.drop(columns=columns_to_drop, errors='ignore')

# One-hot encoding
categorical_cols = ['Gender', 'Blood Type', 'Medical Condition', 
                   'Insurance Provider', 'Admission Type', 'Medication']
df_encoded = pd.get_dummies(df_processed, columns=categorical_cols, drop_first=True)

# X та y
y = df_encoded['Test_Result_Normal'].values
X = df_encoded.drop('Test_Result_Normal', axis=1).values

print(f"Ознак: {X.shape[1]}, Зразків: {X.shape[0]}")

# Нормалізація
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Поділ на train/test
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Train: {X_train.shape[0]}, Test: {X_test.shape[0]}\n")

# ============================================================================
# 3. Реалізація логістичної регресії
# ============================================================================
print("🎯 Реалізація логістичної регресії...")

def sigmoid(z):
    """Сигмоїдальна функція"""
    z = np.clip(z, -500, 500)
    return 1 / (1 + np.exp(-z))

def compute_loss(X, y, weights, bias):
    """Binary Cross-Entropy Loss"""
    m = len(y)
    z = X.dot(weights) + bias
    y_pred = sigmoid(z)
    
    epsilon = 1e-15
    y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
    
    loss = -1/m * np.sum(y * np.log(y_pred) + (1 - y) * np.log(1 - y_pred))
    return loss

def train_logistic_regression(X, y, learning_rate=0.1, n_epochs=50):
    """Навчання моделі mini-batch GD"""
    
    # Ініціалізація
    n_features = X.shape[1]
    weights = np.random.randn(n_features) * 0.01
    bias = 0
    
    losses = []
    batch_size = 32
    
    for epoch in range(n_epochs):
        # Перемішуємо дані
        indices = np.random.permutation(len(X))
        X_shuffled = X[indices]
        y_shuffled = y[indices]
        
        # Mini-batch
        for i in range(0, len(X), batch_size):
            X_batch = X_shuffled[i:i+batch_size]
            y_batch = y_shuffled[i:i+batch_size]
            
            # Forward pass
            z = X_batch.dot(weights) + bias
            y_pred = sigmoid(z)
            
            # Градієнти
            m = len(y_batch)
            dw = 1/m * X_batch.T.dot(y_pred - y_batch)
            db = 1/m * np.sum(y_pred - y_batch)
            
            # Оновлення ваг
            weights -= learning_rate * dw
            bias -= learning_rate * db
        
        # Loss після епохи
        loss = compute_loss(X, y, weights, bias)
        losses.append(loss)
        
        if epoch % 10 == 0:
            print(f"  Епоха {epoch:3d}: Loss = {loss:.4f}")
    
    return weights, bias, losses

# Навчання
print("\n")
weights, bias, losses = train_logistic_regression(X_train, y_train, 
                                                   learning_rate=0.1, 
                                                   n_epochs=50)
print("\n✓ Навчання завершено!\n")

# ============================================================================
# 4. Оцінка моделі
# ============================================================================
print("📈 Оцінка на тестовому наборі...")

# Прогнози
z_test = X_test.dot(weights) + bias
y_pred_proba = sigmoid(z_test)
y_pred = (y_pred_proba >= 0.5).astype(int)

# Метрики
tn = np.sum((y_test == 0) & (y_pred == 0))
fp = np.sum((y_test == 0) & (y_pred == 1))
fn = np.sum((y_test == 1) & (y_pred == 0))
tp = np.sum((y_test == 1) & (y_pred == 1))

accuracy = (tp + tn) / (tp + tn + fp + fn)
precision = tp / (tp + fp) if (tp + fp) > 0 else 0
recall = tp / (tp + fn) if (tp + fn) > 0 else 0
f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

print(f"\n{'='*50}")
print(f"{'РЕЗУЛЬТАТИ':^50}")
print(f"{'='*50}")
print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-Score:  {f1:.4f}")
print(f"{'='*50}\n")

print("Confusion Matrix:")
print(f"              Predicted")
print(f"            Neg    Pos")
print(f"Actual Neg  {tn:3d}    {fp:3d}")
print(f"       Pos  {fn:3d}    {tp:3d}\n")

# ============================================================================
# 5. Візуалізація
# ============================================================================
print("📊 Створення візуалізацій...")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Learning curve
axes[0].plot(losses, linewidth=2, color='blue')
axes[0].set_xlabel('Епоха', fontsize=11)
axes[0].set_ylabel('Loss', fontsize=11)
axes[0].set_title('Крива навчання', fontsize=12, fontweight='bold')
axes[0].grid(True, alpha=0.3)

# Confusion Matrix
cm = np.array([[tn, fp], [fn, tp]])
im = axes[1].imshow(cm, cmap='Blues', aspect='auto')
axes[1].set_xticks([0, 1])
axes[1].set_yticks([0, 1])
axes[1].set_xticklabels(['Negative', 'Positive'])
axes[1].set_yticklabels(['Negative', 'Positive'])
axes[1].set_xlabel('Predicted', fontsize=11)
axes[1].set_ylabel('Actual', fontsize=11)
axes[1].set_title('Confusion Matrix', fontsize=12, fontweight='bold')

# Додаємо числа в клітинки
for i in range(2):
    for j in range(2):
        text = axes[1].text(j, i, cm[i, j], ha="center", va="center", 
                           color="white" if cm[i, j] > cm.max()/2 else "black",
                           fontsize=20, fontweight='bold')

plt.colorbar(im, ax=axes[1])
plt.tight_layout()
plt.savefig('quick_test_lab2_results.png', dpi=300, bbox_inches='tight')
print("✓ Графіки збережено у 'quick_test_lab2_results.png'\n")
plt.show()

# ============================================================================
# 6. Висновок
# ============================================================================
print("="*70)
print("✅ ТЕСТ ЗАВЕРШЕНО УСПІШНО!")
print("="*70)

if f1 > 0.7:
    quality = "ВІДМІННА"
    emoji = "🌟"
elif f1 > 0.5:
    quality = "ХОРОША"
    emoji = "👍"
else:
    quality = "ЗАДОВІЛЬНА"
    emoji = "⚠️"

print(f"\n{emoji} Якість моделі: {quality}")
print(f"   F1-Score: {f1:.4f}")
print(f"   Accuracy: {accuracy:.4f}")

# Аналіз помилок
if fp > fn:
    print(f"\n⚠️  False Positive > False Negative ({fp} vs {fn})")
    print("    Модель схильна класифікувати Abnormal як Normal")
    print("    У медичному контексті це може бути небезпечно!")
elif fn > fp:
    print(f"\n⚠️  False Negative > False Positive ({fn} vs {fp})")
    print("    Модель схильна класифікувати Normal як Abnormal")
    print("    Краще перестрахуватися в медицині")
else:
    print("\n✓ Збалансована кількість помилок обох типів")

print("\n💡 Наступні кроки:")
print("   1. Запустіть повний код для порівняння SGD, Mini-batch, L1, L2")
print("   2. Проаналізуйте криві навчання")
print("   3. Експериментуйте з гіперпараметрами")
print("   4. Створіть детальний звіт\n")
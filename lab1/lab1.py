# ============================================================================
# ПРАКТИЧНА РОБОТА №1: Множинна лінійна регресія методом градієнтного спуску
# ============================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from scipy import stats
from scipy.stats import shapiro
import warnings
warnings.filterwarnings('ignore')

# Налаштування графіків
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

print("=" * 80)
print("ПРАКТИЧНА РОБОТА №1: Множинна лінійна регресія")
print("=" * 80)

# ============================================================================
# 1. ЗАВАНТАЖЕННЯ ТА РОЗВІДКОВИЙ АНАЛІЗ ДАНИХ (EDA)
# ============================================================================

print("\n" + "=" * 80)
print("КРОК 1: Завантаження та аналіз даних")
print("=" * 80)

# Завантаження даних
df = pd.read_csv(r"C:\tarastarasiuk\ml\lab1\Student_Performance.csv")

print("\n1.1. Основна інформація про датасет:")
print(f"Розмір датасету: {df.shape[0]} рядків, {df.shape[1]} стовпців")
print("\nПерші 5 рядків:")
print(df.head())

print("\n1.2. Інформація про типи даних:")
print(df.info())

print("\n1.3. Статистичний опис:")
print(df.describe())

print("\n1.4. Перевірка на пропущені значення:")
missing_values = df.isnull().sum()
print(missing_values)
if missing_values.sum() == 0:
    print("✓ Пропущених значень немає")

# Візуалізація кореляцій
print("\n1.5. Аналіз кореляцій:")
plt.figure(figsize=(12, 8))
# Спочатку кодуємо категоріальні змінні для кореляції
df_encoded = df.copy()
for col in df_encoded.select_dtypes(include=['object']).columns:
    le = LabelEncoder()
    df_encoded[col] = le.fit_transform(df_encoded[col])

correlation_matrix = df_encoded.corr()
sns.heatmap(correlation_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
            center=0, square=True, linewidths=1)
plt.title('Теплова карта кореляцій')
plt.tight_layout()
plt.savefig('correlation_heatmap.png', dpi=300, bbox_inches='tight')
plt.show()

print("\nКореляція з Performance Index:")
print(correlation_matrix['Performance Index'].sort_values(ascending=False))

# ============================================================================
# 2. ПІДГОТОВКА ДАНИХ
# ============================================================================

print("\n" + "=" * 80)
print("КРОК 2: Підготовка даних")
print("=" * 80)

# Обробка категоріальних змінних
print("\n2.1. Обробка категоріальних змінних:")
df_processed = df.copy()

# Знаходимо всі категоріальні стовпці
categorical_columns = df_processed.select_dtypes(include=['object']).columns.tolist()
print(f"Категоріальні змінні: {categorical_columns}")

# Кодування категоріальних змінних
label_encoders = {}
for col in categorical_columns:
    le = LabelEncoder()
    df_processed[col] = le.fit_transform(df_processed[col])
    label_encoders[col] = le
    print(f"  - {col}: {list(le.classes_)}")

print("\n2.2. Вибір ознак та цільової змінної:")
# Цільова змінна
y = df_processed['Performance Index'].values
print(f"Цільова змінна: Performance Index")

# Ознаки (всі крім цільової)
X = df_processed.drop('Performance Index', axis=1).values
feature_names = df_processed.drop('Performance Index', axis=1).columns.tolist()
print(f"Кількість ознак: {len(feature_names)}")
print(f"Ознаки: {feature_names}")

print("\n2.3. Поділ на навчальну та тестову вибірки:")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"Навчальна вибірка: {X_train.shape[0]} зразків")
print(f"Тестова вибірка: {X_test.shape[0]} зразків")

print("\n2.4. Стандартизація ознак:")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print("✓ Дані стандартизовані")

# Додаємо стовпчик одиниць для intercept (β₀)
X_train_final = np.c_[np.ones(X_train_scaled.shape[0]), X_train_scaled]
X_test_final = np.c_[np.ones(X_test_scaled.shape[0]), X_test_scaled]
print(f"✓ Додано стовпчик одиниць для intercept")
print(f"Фінальна розмірність навчальних даних: {X_train_final.shape}")

# ============================================================================
# 3. РЕАЛІЗАЦІЯ ГРАДІЄНТНОГО СПУСКУ
# ============================================================================

print("\n" + "=" * 80)
print("КРОК 3: Реалізація градієнтного спуску")
print("=" * 80)

def compute_cost(X, y, beta):
    """
    Обчислення функції втрат (MSE)
    
    Parameters:
    X: матриця ознак (n x m)
    y: вектор цільових значень (n,)
    beta: вектор параметрів (m,)
    
    Returns:
    mse: середня квадратична помилка
    """
    m = len(y)
    predictions = X.dot(beta)
    errors = predictions - y
    mse = (1 / m) * np.sum(errors ** 2)
    return mse

def gradient_descent(X, y, beta, learning_rate, epochs, verbose=True):
    """
    Градієнтний спуск для лінійної регресії
    
    Parameters:
    X: матриця ознак
    y: вектор цільових значень
    beta: початковий вектор параметрів
    learning_rate: швидкість навчання
    epochs: кількість епох
    verbose: виводити прогрес
    
    Returns:
    beta: оптимізовані параметри
    cost_history: історія значень функції втрат
    """
    m = len(y)
    cost_history = []
    
    for epoch in range(epochs):
        # Обчислення передбачень
        predictions = X.dot(beta)
        
        # Обчислення помилки
        errors = predictions - y
        
        # Обчислення градієнта (похідна MSE за beta)
        gradient = (1 / m) * X.T.dot(errors)
        
        # Оновлення ваг
        beta = beta - learning_rate * gradient
        
        # Збереження поточного MSE для історії
        cost = compute_cost(X, y, beta)
        cost_history.append(cost)
        
        # Виведення прогресу
        if verbose and (epoch % 100 == 0 or epoch == epochs - 1):
            print(f"Епоха {epoch:4d}: MSE = {cost:.4f}")
    
    return beta, cost_history

print("\n3.1. Ініціалізація параметрів:")
# Ініціалізуємо параметри нулями
beta_init = np.zeros(X_train_final.shape[1])
print(f"Кількість параметрів: {len(beta_init)}")

# Гіперпараметри
learning_rate = 0.01
epochs = 1000
print(f"Швидкість навчання (learning rate): {learning_rate}")
print(f"Кількість епох: {epochs}")

print("\n3.2. Навчання моделі:")
beta_final, cost_history = gradient_descent(
    X_train_final, y_train, beta_init, learning_rate, epochs, verbose=True
)

print("\n3.3. Фінальні параметри моделі:")
print(f"β₀ (intercept): {beta_final[0]:.4f}")
for i, name in enumerate(feature_names):
    print(f"β_{i+1} ({name}): {beta_final[i+1]:.4f}")

# Візуалізація навчання
print("\n3.4. Візуалізація збіжності:")
plt.figure(figsize=(10, 6))
plt.plot(cost_history, linewidth=2)
plt.xlabel('Епоха', fontsize=12)
plt.ylabel('MSE', fontsize=12)
plt.title('Збіжність градієнтного спуску', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3)
plt.savefig('convergence_plot.png', dpi=300, bbox_inches='tight')
plt.show()

print(f"Початкове MSE: {cost_history[0]:.4f}")
print(f"Фінальне MSE: {cost_history[-1]:.4f}")
print(f"Зменшення MSE: {cost_history[0] - cost_history[-1]:.4f}")

# ============================================================================
# 4. ОЦІНКА ЯКОСТІ МОДЕЛІ
# ============================================================================

print("\n" + "=" * 80)
print("КРОК 4: Оцінка якості моделі")
print("=" * 80)

# Прогнозування на тестових даних
y_pred_train = X_train_final.dot(beta_final)
y_pred_test = X_test_final.dot(beta_final)

# Обчислення метрик
print("\n4.1. Метрики на навчальній вибірці:")
mse_train = np.mean((y_train - y_pred_train) ** 2)
rmse_train = np.sqrt(mse_train)
mae_train = np.mean(np.abs(y_train - y_pred_train))
r2_train = 1 - (np.sum((y_train - y_pred_train) ** 2) / 
                 np.sum((y_train - np.mean(y_train)) ** 2))

print(f"MSE:  {mse_train:.4f}")
print(f"RMSE: {rmse_train:.4f}")
print(f"MAE:  {mae_train:.4f}")
print(f"R²:   {r2_train:.4f}")

print("\n4.2. Метрики на тестовій вибірці:")
mse_test = np.mean((y_test - y_pred_test) ** 2)
rmse_test = np.sqrt(mse_test)
mae_test = np.mean(np.abs(y_test - y_pred_test))
r2_test = 1 - (np.sum((y_test - y_pred_test) ** 2) / 
                np.sum((y_test - np.mean(y_test)) ** 2))

print(f"MSE:  {mse_test:.4f}")
print(f"RMSE: {rmse_test:.4f}")
print(f"MAE:  {mae_test:.4f}")
print(f"R²:   {r2_test:.4f}")

# Порівняння з базовою моделлю
print("\n4.3. Порівняння з базовою моделлю (передбачення середнього):")
baseline_pred = np.full_like(y_test, np.mean(y_train))
mse_baseline = np.mean((y_test - baseline_pred) ** 2)
r2_baseline = 1 - (np.sum((y_test - baseline_pred) ** 2) / 
                    np.sum((y_test - np.mean(y_test)) ** 2))

print(f"Baseline MSE: {mse_baseline:.4f}")
print(f"Baseline R²:  {r2_baseline:.4f}")
print(f"Поліпшення MSE: {((mse_baseline - mse_test) / mse_baseline * 100):.2f}%")

# Візуалізація прогнозів
fig, axes = plt.subplots(1, 2, figsize=(15, 5))

# Тренувальні дані
axes[0].scatter(y_train, y_pred_train, alpha=0.5, s=30)
axes[0].plot([y_train.min(), y_train.max()], 
             [y_train.min(), y_train.max()], 
             'r--', lw=2, label='Ідеальне передбачення')
axes[0].set_xlabel('Реальні значення', fontsize=12)
axes[0].set_ylabel('Передбачені значення', fontsize=12)
axes[0].set_title(f'Навчальна вибірка (R² = {r2_train:.4f})', fontsize=12, fontweight='bold')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Тестові дані
axes[1].scatter(y_test, y_pred_test, alpha=0.5, s=30, color='green')
axes[1].plot([y_test.min(), y_test.max()], 
             [y_test.min(), y_test.max()], 
             'r--', lw=2, label='Ідеальне передбачення')
axes[1].set_xlabel('Реальні значення', fontsize=12)
axes[1].set_ylabel('Передбачені значення', fontsize=12)
axes[1].set_title(f'Тестова вибірка (R² = {r2_test:.4f})', fontsize=12, fontweight='bold')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('predictions_plot.png', dpi=300, bbox_inches='tight')
plt.show()

# ============================================================================
# 5. ПЕРЕВІРКА ПРИПУЩЕНЬ КЛАСИЧНОЇ ЛІНІЙНОЇ РЕГРЕСІЇ
# ============================================================================

print("\n" + "=" * 80)
print("КРОК 5: Перевірка припущень МНК")
print("=" * 80)

# Обчислюємо залишки
residuals = y_test - y_pred_test

# ============================================================================
# 5.1. ЛІНІЙНІСТЬ ЗВ'ЯЗКУ
# ============================================================================

print("\n5.1. ПРИПУЩЕННЯ 1: Лінійність зв'язку")
print("-" * 50)

plt.figure(figsize=(10, 6))
plt.scatter(y_pred_test, residuals, alpha=0.5, s=30)
plt.axhline(y=0, color='r', linestyle='--', linewidth=2)
plt.xlabel('Передбачені значення', fontsize=12)
plt.ylabel('Залишки', fontsize=12)
plt.title('Графік залишків vs передбачених значень', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3)
plt.savefig('residuals_plot.png', dpi=300, bbox_inches='tight')
plt.show()

print("Аналіз:")
print("✓ Якщо залишки випадково розподілені навколо 0 - припущення виконується")
print("✗ Якщо видно систематичний паттерн (крива) - порушення лінійності")

# ============================================================================
# 5.2. ВІДСУТНІСТЬ МУЛЬТИКОЛІНЕАРНОСТІ (VIF)
# ============================================================================

print("\n5.2. ПРИПУЩЕННЯ 2: Відсутність мультиколінеарності")
print("-" * 50)

def calculate_vif(X):
    """Розрахунок VIF для кожної ознаки"""
    vif_data = []
    
    for i in range(X.shape[1]):
        # Для кожної ознаки будуємо регресію на всі інші
        X_i = X[:, i]
        X_others = np.delete(X, i, axis=1)
        
        # Додаємо intercept
        X_others_with_intercept = np.c_[np.ones(X_others.shape[0]), X_others]
        
        # Обчислюємо R²
        beta_temp = np.linalg.lstsq(X_others_with_intercept, X_i, rcond=None)[0]
        predictions = X_others_with_intercept.dot(beta_temp)
        
        ss_res = np.sum((X_i - predictions) ** 2)
        ss_tot = np.sum((X_i - np.mean(X_i)) ** 2)
        r2 = 1 - (ss_res / ss_tot)
        
        # Обчислюємо VIF
        vif = 1 / (1 - r2) if r2 < 0.9999 else np.inf
        vif_data.append(vif)
    
    return vif_data

vif_values = calculate_vif(X_train_scaled)

print("\nVIF (Variance Inflation Factor) для кожної ознаки:")
print("-" * 50)
for i, (name, vif) in enumerate(zip(feature_names, vif_values)):
    status = "✓" if vif < 10 else "✗"
    print(f"{status} {name:30s}: VIF = {vif:8.2f}")

print("\nІнтерпретація:")
print("  VIF < 5  : Немає мультиколінеарності")
print("  VIF 5-10 : Помірна мультиколінеарність")
print("  VIF > 10 : Сильна мультиколінеарність (проблема!)")

# ============================================================================
# 5.3. НОРМАЛЬНІСТЬ ЗАЛИШКІВ
# ============================================================================

print("\n5.3. ПРИПУЩЕННЯ 3: Нормальність залишків")
print("-" * 50)

fig, axes = plt.subplots(1, 2, figsize=(15, 5))

# Q-Q plot
stats.probplot(residuals, dist="norm", plot=axes[0])
axes[0].set_title('Q-Q Plot залишків', fontsize=12, fontweight='bold')
axes[0].grid(True, alpha=0.3)

# Гістограма залишків
axes[1].hist(residuals, bins=30, edgecolor='black', alpha=0.7)
axes[1].axvline(x=0, color='r', linestyle='--', linewidth=2)
axes[1].set_xlabel('Залишки', fontsize=12)
axes[1].set_ylabel('Частота', fontsize=12)
axes[1].set_title('Розподіл залишків', fontsize=12, fontweight='bold')
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('normality_test.png', dpi=300, bbox_inches='tight')
plt.show()

# Тест Shapiro-Wilk
if len(residuals) <= 5000:
    stat, p_value = shapiro(residuals)
    print(f"\nТест Shapiro-Wilk:")
    print(f"Статистика: {stat:.4f}")
    print(f"p-value: {p_value:.4f}")
    
    if p_value > 0.05:
        print("✓ Залишки мають нормальний розподіл (p > 0.05)")
    else:
        print("✗ Залишки НЕ мають нормальний розподіл (p < 0.05)")
else:
    print("Датасет занадто великий для тесту Shapiro-Wilk")

# ============================================================================
# 5.4. ГОМОСКЕДАСТИЧНІСТЬ
# ============================================================================

print("\n5.4. ПРИПУЩЕННЯ 4: Гомоскедастичність (постійна дисперсія)")
print("-" * 50)

# Використовуємо той самий графік залишків
plt.figure(figsize=(10, 6))
plt.scatter(y_pred_test, np.abs(residuals), alpha=0.5, s=30)
plt.xlabel('Передбачені значення', fontsize=12)
plt.ylabel('|Залишки|', fontsize=12)
plt.title('Абсолютні залишки vs передбачених значень', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3)
plt.savefig('homoscedasticity_test.png', dpi=300, bbox_inches='tight')
plt.show()

print("Аналіз:")
print("✓ Якщо ширина 'хмари' постійна - гомоскедастичність виконується")
print("✗ Якщо 'воронка' (дисперсія зростає/зменшується) - гетероскедастичність")

# ============================================================================
# 5.5. ВІДСУТНІСТЬ АВТОКОРЕЛЯЦІЇ ЗАЛИШКІВ
# ============================================================================

print("\n5.5. ПРИПУЩЕННЯ 5: Відсутність автокореляції")
print("-" * 50)

# Графік послідовності залишків
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot(residuals, marker='o', linestyle='', alpha=0.5, markersize=4)
plt.axhline(y=0, color='r', linestyle='--', linewidth=2)
plt.xlabel('Індекс спостереження', fontsize=12)
plt.ylabel('Залишки', fontsize=12)
plt.title('Послідовність залишків', fontsize=12, fontweight='bold')
plt.grid(True, alpha=0.3)

# Автокореляційна функція (лаг 1)
plt.subplot(1, 2, 2)
residuals_lag1 = residuals[:-1]
residuals_current = residuals[1:]
plt.scatter(residuals_lag1, residuals_current, alpha=0.5, s=30)
plt.xlabel('Залишок (t)', fontsize=12)
plt.ylabel('Залишок (t+1)', fontsize=12)
plt.title('Автокореляція залишків (лаг=1)', fontsize=12, fontweight='bold')
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('autocorrelation_test.png', dpi=300, bbox_inches='tight')
plt.show()

# Тест Дарбіна-Вотсона
def durbin_watson(residuals):
    """Обчислення статистики Дарбіна-Вотсона"""
    diff = np.diff(residuals)
    dw = np.sum(diff**2) / np.sum(residuals**2)
    return dw

dw_stat = durbin_watson(residuals)
print(f"\nТест Дарбіна-Вотсона: {dw_stat:.4f}")
print("Інтерпретація:")
print("  DW ≈ 2.0: Немає автокореляції")
print("  DW < 2.0: Позитивна автокореляція")
print("  DW > 2.0: Негативна автокореляція")

if 1.5 < dw_stat < 2.5:
    print("✓ Автокореляція відсутня")
else:
    print("✗ Можлива автокореляція")

# ============================================================================
# 5.6. ВІДСУТНІСТЬ ВИКИДІВ ТА ВПЛИВОВИХ СПОСТЕРЕЖЕНЬ
# ============================================================================

print("\n5.6. ПРИПУЩЕННЯ 6: Відсутність викидів та впливових спостережень")
print("-" * 50)

# Стандартизовані залишки
standardized_residuals = residuals / np.std(residuals)

# Пошук викидів (|залишок| > 3σ)
outliers = np.abs(standardized_residuals) > 3
n_outliers = np.sum(outliers)

print(f"\nВикиди (|залишок| > 3σ):")
print(f"Кількість викидів: {n_outliers} ({n_outliers/len(residuals)*100:.2f}%)")

if n_outliers > 0:
    print(f"Індекси викидів: {np.where(outliers)[0]}")
    print("✗ Виявлено викиди")
else:
    print("✓ Викидів не виявлено")

# Візуалізація
fig, axes = plt.subplots(1, 2, figsize=(15, 5))

# Стандартизовані залишки
axes[0].scatter(range(len(standardized_residuals)), standardized_residuals, 
                alpha=0.5, s=30)
axes[0].axhline(y=3, color='r', linestyle='--', linewidth=2, label='±3σ')
axes[0].axhline(y=-3, color='r', linestyle='--', linewidth=2)
axes[0].axhline(y=0, color='black', linestyle='-', linewidth=1)
axes[0].set_xlabel('Індекс спостереження', fontsize=12)
axes[0].set_ylabel('Стандартизовані залишки', fontsize=12)
axes[0].set_title('Виявлення викидів', fontsize=12, fontweight='bold')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Box plot залишків
axes[1].boxplot(residuals, vert=True)
axes[1].set_ylabel('Залишки', fontsize=12)
axes[1].set_title('Box Plot залишків', fontsize=12, fontweight='bold')
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('outliers_test.png', dpi=300, bbox_inches='tight')
plt.show()

# ============================================================================
# 6. ФІНАЛЬНИЙ ЗВІТ
# ============================================================================

print("\n" + "=" * 80)
print("ФІНАЛЬНИЙ ЗВІТ")
print("=" * 80)

print("\n📊 МЕТРИКИ МОДЕЛІ:")
print("-" * 50)
print(f"MSE (Test):   {mse_test:.4f}")
print(f"RMSE (Test):  {rmse_test:.4f}")
print(f"MAE (Test):   {mae_test:.4f}")
print(f"R² (Test):    {r2_test:.4f}")

print("\n✅ ПЕРЕВІРКА ПРИПУЩЕНЬ МНК:")
print("-" * 50)
print("1. Лінійність зв'язку:              [Перевірте графік залишків]")
print("2. Відсутність мультиколінеарності: [Перевірте VIF < 10]")
print(f"3. Нормальність залишків:           [p-value = {p_value:.4f}]")
print("4. Гомоскедастичність:              [Перевірте графік |залишків|]")
print(f"5. Відсутність автокореляції:       [DW = {dw_stat:.4f}]")
print(f"6. Відсутність викидів:             [{n_outliers} викидів]")

print("\n💡 ВИСНОВКИ:")
print("-" * 50)
print(f"Модель пояснює {r2_test*100:.2f}% варіації цільової змінної.")
print(f"Середня помилка прогнозу: {mae_test:.4f} одиниць Performance Index.")

if r2_test > 0.7:
    print("✓ Модель має хорошу якість прогнозування")
elif r2_test > 0.5:
    print("⚠ Модель має задовільну якість прогнозування")
else:
    print("✗ Модель має низьку якість прогнозування")

print("\n" + "=" * 80)
print("АНАЛІЗ ЗАВЕРШЕНО!")
print("=" * 80)
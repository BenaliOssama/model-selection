import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import validation_curve, learning_curve

X, y = make_classification(n_samples=100000, n_features=30, n_informative=10, flip_y=0.2)

# Question 1: Validation curve
param_range = np.arange(1, 30, 2)
train_scores, test_scores = validation_curve(
    RandomForestClassifier(),
    X, y,
    param_name="max_depth",
    param_range=param_range,
    scoring="roc_auc",
    n_jobs=-1
)

train_mean = np.mean(train_scores, axis=1)
train_std = np.std(train_scores, axis=1)
test_mean = np.mean(test_scores, axis=1)
test_std = np.std(test_scores, axis=1)

plt.figure()
plt.plot(param_range, train_mean, label="Training score")
plt.fill_between(param_range, train_mean - train_std, train_mean + train_std, alpha=0.2)
plt.plot(param_range, test_mean, label="Cross-validation score")
plt.fill_between(param_range, test_mean - test_std, test_mean + test_std, alpha=0.2)
plt.xlabel("max_depth")
plt.ylabel("ROC AUC")
plt.title("Validation Curve - Random Forest")
plt.legend()
plt.savefig("w2_day5_ex5_q1.png")
plt.show()

# Question 2: Learning curve
clf = RandomForestClassifier(max_depth=12)
train_sizes, train_scores_lc, test_scores_lc, fit_times, score_times = learning_curve(
    clf, X, y,
    cv=10,
    n_jobs=-1,
    return_times=True
)

train_mean_lc = np.mean(train_scores_lc, axis=1)
train_std_lc = np.std(train_scores_lc, axis=1)
test_mean_lc = np.mean(test_scores_lc, axis=1)
test_std_lc = np.std(test_scores_lc, axis=1)
fit_times_mean = np.mean(fit_times, axis=1)
fit_times_std = np.std(fit_times, axis=1)
score_times_mean = np.mean(score_times, axis=1)

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Plot 1: Learning curve
axes[0].plot(train_sizes, train_mean_lc, label="Training score")
axes[0].fill_between(train_sizes, train_mean_lc - train_std_lc, train_mean_lc + train_std_lc, alpha=0.2)
axes[0].plot(train_sizes, test_mean_lc, label="Cross-validation score")
axes[0].fill_between(train_sizes, test_mean_lc - test_std_lc, test_mean_lc + test_std_lc, alpha=0.2)
axes[0].set_xlabel("Training examples")
axes[0].set_ylabel("Score")
axes[0].set_title("Learning Curve")
axes[0].legend()

# Plot 2: Scalability
axes[1].plot(train_sizes, fit_times_mean)
axes[1].fill_between(train_sizes, fit_times_mean - fit_times_std, fit_times_mean + fit_times_std, alpha=0.2)
axes[1].set_xlabel("Training examples")
axes[1].set_ylabel("Fit times (s)")
axes[1].set_title("Scalability of the model")

# Plot 3: Performance
axes[2].plot(fit_times_mean, test_mean_lc)
axes[2].fill_between(fit_times_mean, test_mean_lc - test_std_lc, test_mean_lc + test_std_lc, alpha=0.2)
axes[2].set_xlabel("Fit times (s)")
axes[2].set_ylabel("Score")
axes[2].set_title("Performance of the model")

plt.tight_layout()
plt.savefig("w2_day5_ex5_q2.png")
plt.show()

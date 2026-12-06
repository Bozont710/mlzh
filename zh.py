import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, davies_bouldin_score
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

digits = load_digits()
X = digits.data
y = digits.target
print(f'records: {X.shape[0]}')
print(f'attributes: {X.shape[1]}')
print(f'number of classes: {len(np.unique(y))}')

df = pd.DataFrame(X, columns=digits.feature_names)
df['target'] = y
cols = ['pixel_0_2', 'pixel_0_3', 'pixel_0_4', 'pixel_0_5', 'target']
sns.pairplot(df[cols], hue='target')
plt.show()

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=True, random_state=2026)

tree = DecisionTreeClassifier(max_depth=4, criterion='entropy')
tree.fit(X_train, y_train)
tree_score = tree.score(X_test, y_test)
log_reg = LogisticRegression(max_iter=500)
log_reg.fit(X_train, y_train)
log_reg_score = log_reg.score(X_test, y_test)
nn = MLPClassifier(hidden_layer_sizes=(4), activation='logistic', max_iter=2000)
nn.fit(X_train, y_train)
nn_score = nn.score(X_test, y_test)

print(f'Decision Tree score: {tree_score * 100}%')
print(f'Logistic Regression score: {log_reg_score * 100}%')
print(f'Neural Network score: {nn_score * 100}%')

log_reg_y_pred = log_reg.predict(X_test)
cm_log_reg_test = confusion_matrix(y_test, log_reg_y_pred)
disp = ConfusionMatrixDisplay(cm_log_reg_test, display_labels=digits.target_names)
disp.plot(cmap=plt.cm.Blues)
plt.show()

k_range = range(2, 31)
db_indexes = []

for k in k_range:
    kmeans = KMeans(n_clusters=k)
    pred = kmeans.fit_predict(X)
    db = davies_bouldin_score(X, pred)
    db_indexes.append(k)

optimal_index = np.argmin(db_indexes)
optimal_k = k_range[optimal_index]
min_db = db_indexes[optimal_index]

print(f'Optimal number of clusters: {optimal_k}')

optimal_kmeans = KMeans(n_clusters=optimal_k)
optimal_pred = optimal_kmeans.fit_predict(X)

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)

plt.scatter(X_pca[:, 0], X_pca[:, 1], c=optimal_pred)
plt.show()

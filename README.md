<p align="center">
  <img src="assets/header.gif" alt="Mall Customer Segmentation animated header" width="100%">
</p>

<h1 align="center">🛍️ Mall Customer Segmentation</h1>
<h3 align="center">Unsupervised Learning · K-Means · Agglomerative Hierarchical · DBSCAN</h3>

<p align="center">
  <b>A complete, end-to-end customer segmentation project on the Kaggle Mall Customers dataset —<br>
  from raw CSV to 5 named, business-ready customer segments, compared across three clustering algorithms.</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/scikit--learn-1.6-F7931E?style=flat-square&logo=scikitlearn&logoColor=white" alt="sklearn">
  <img src="https://img.shields.io/badge/pandas-2.2-150458?style=flat-square&logo=pandas&logoColor=white" alt="pandas">
  <img src="https://img.shields.io/badge/numpy-2.3-013243?style=flat-square&logo=numpy&logoColor=white" alt="numpy">
  <img src="https://img.shields.io/badge/Matplotlib-3.11-115577?style=flat-square" alt="matplotlib">
  <img src="https://img.shields.io/badge/Seaborn-0.13-20BEFF?style=flat-square" alt="seaborn">
  <img src="https://img.shields.io/badge/SciPy-1.17-8CAAE6?style=flat-square" alt="scipy">
  <img src="https://img.shields.io/badge/Clusters-5-8AC926?style=flat-square" alt="clusters">
  <img src="https://img.shields.io/badge/License-CC0-green?style=flat-square" alt="license">
  <img src="https://img.shields.io/badge/PR1-Unsupervised_Learning-CC0000?style=flat-square" alt="pr1">
</p>

<p align="center">
  <a href="https://github.com/DevanshiBachhote2007/Customer_segment/blob/main/UL_PR1.ipynb"><img src="https://img.shields.io/badge/📓_Jupyter_Notebook-UL_PR1.ipynb-CC0000?style=for-the-badge&logo=jupyter&logoColor=white" alt="Notebook"></a>
  <a href="https://github.com/DevanshiBachhote2007/Customer_segment/blob/main/PR%201.pdf"><img src="https://img.shields.io/badge/❓_Question_Paper-PR_1.pdf-1F70B8?style=for-the-badge&logo=adobeacrobatreader&logoColor=white" alt="Question paper"></a>
  <a href="https://github.com/DevanshiBachhote2007/Customer_segment/blob/main/UL_PR1_Theory_Handbook.pdf"><img src="https://img.shields.io/badge/📖_Theory_Handbook-PDF-8AC926?style=for-the-badge&logo=mdbook&logoColor=black" alt="Theory handbook"></a>
  <a href="#-video-explanation"><img src="https://img.shields.io/badge/🎥_Video_Explanation-Watch-FF0000?style=for-the-badge&logo=youtube&logoColor=white" alt="Video"></a>
  <a href="https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python"><img src="https://img.shields.io/badge/📊_Dataset-Kaggle-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white" alt="Dataset"></a>
</p>

<p align="center">
  <a href="#-table-of-contents">Contents</a> •
  <a href="#-project-overview">Overview</a> •
  <a href="#-dataset">Dataset</a> •
  <a href="#-project-pipeline">Pipeline</a> •
  <a href="#-step-by-step-methodology">Methodology</a> •
  <a href="#-results--business-insights">Results</a> •
  <a href="#-algorithm-comparison">Comparison</a> •
  <a href="#-how-to-run">Run it</a>
</p>

---

## 📌 Table of Contents

1. [Project Overview](#-project-overview)
2. [Problem Statement](#-problem-statement)
3. [Dataset](#-dataset)
4. [Project Pipeline](#-project-pipeline)
5. [Step-by-Step Methodology](#-step-by-step-methodology)
   - 5.1 [Loading & Cleaning](#51-step-1--loading--cleaning-the-data)
   - 5.2 [Exploratory Data Analysis](#52-step-2--exploratory-data-analysis-eda)
   - 5.3 [Feature Scaling](#53-step-3--feature-scaling-why-it-is-not-optional)
   - 5.4 [Feature Selection](#54-step-4--feature-selection)
   - 5.5 [K-Means Clustering](#55-step-5--k-means-clustering)
   - 5.6 [Hierarchical Clustering](#56-step-6--agglomerative-hierarchical-clustering)
   - 5.7 [DBSCAN](#57-step-7--dbscan-density-based-clustering)
   - 5.8 [Cluster Evaluation](#58-step-8--evaluating-the-clusters)
6. [Results & Business Insights](#-results--business-insights)
7. [Algorithm Comparison](#-algorithm-comparison)
8. [Repository Structure](#-repository-structure)
9. [How to Run](#-how-to-run)
10. [Video Explanation](#-video-explanation)
11. [Theory Handbook](#-theory-handbook)
12. [PR 1 Rubric Coverage](#-pr-1-rubric-coverage)
13. [Key Takeaways](#-key-takeaways)
14. [Author](#-author)

---

## 🎯 Project Overview

Shopping malls collect a lot of data about their customers, but raw data alone cannot tell the
marketing team *who* to target with *what*. This project takes the **Mall Customer Segmentation
dataset** (200 anonymised customers from Kaggle) and uses **unsupervised learning** to discover the
natural customer groups hidden inside it — without anyone telling the algorithm how many groups
exist or what they look like.

Three fundamentally different clustering algorithms are applied to the same data:

| Algorithm | Family | Core question it answers |
|---|---|---|
| **K-Means** | Partitional | *"Where are the k centre points of the data?"* |
| **Agglomerative Hierarchical (Ward)** | Hierarchical | *"How does the data nest into a tree of merges?"* |
| **DBSCAN** | Density-based | *"Where is the data dense, and which points are outliers?"* |

The number of clusters is **not guessed**: it is justified with the **Elbow Method**, the
**Silhouette Score** and a **dendrogram cut**. Every model is **evaluated with three internal
metrics** (Silhouette, Davies-Bouldin, Calinski-Harabasz), and the winning segmentation is
translated into **named customer segments with concrete marketing actions**.

> 💡 **In one line:** 200 rows of raw customer data in ➜ 5 named, actionable customer segments out,
> with three algorithms cross-checking each other on the way.

---

## ❓ Problem Statement

A mall's marketing team cannot run one single advertisement for every customer: a budget-conscious
visitor and a luxury shopper respond to completely different offers. The business problem is:

> **Divide the mall's customers into homogeneous groups (segments) using only their age, annual
> income and spending behaviour, so that each group can receive its own targeted marketing plan.**

Formally, given a dataset $D = \{x_1, x_2, ..., x_n\}$ with **no labels**, find a partition
$C = \{C_1, C_2, ..., C_k\}$ such that:

- points inside the same cluster $C_j$ are **similar** (small intra-cluster distance), and
- points in different clusters are **dissimilar** (large inter-cluster distance).

Because no ground-truth labels exist, this is an **unsupervised learning** task, and quality is
judged with internal metrics plus business interpretability.

---

## 📊 Dataset

**Source:** [Kaggle – Mall Customer Segmentation Data](https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python) · **License:** CC0 (Public Domain)

| Property | Value |
|---|---|
| File | `Mall_Customers.csv` |
| Rows | 200 customer records |
| Columns | 5 |
| Missing values | **0** |
| Duplicate rows | **0** |
| Domain | Retail / Customer Analytics |

### Column dictionary

| Column | Type | Range | Meaning |
|---|---|---|---|
| `CustomerID` | int | 1–200 | Serial number only → **dropped** before modelling |
| `Gender` | category | Male / Female | Demographic flag → **label-encoded** to 1 / 0 |
| `Age` | int | 18–70 | Customer age in years (mean ≈ 38.9) |
| `Annual Income (k$)` → `Annual_Income` | int | 15–137 | Yearly income in thousand dollars (mean ≈ 60.6) |
| `Spending Score (1-100)` → `Spending_Score` | int | 1–99 | Mall-assigned spending behaviour score, 1 = low spender, 100 = high spender (mean ≈ 50.2) |

### Data quality checks performed

```python
print(df.isnull().sum())        # every column: 0  -> no imputation needed
print(df.duplicated().sum())    # 0               -> no deduplication needed
df.describe()                   # ranges look sensible, no impossible values
```

The dataset is small and clean **on purpose**: it lets all three algorithms be compared side by
side without heavy preprocessing hiding the clustering concepts.

---

## 🔄 Project Pipeline

```mermaid
flowchart TD
    A["📥 Mall_Customers.csv<br/>200 rows x 5 columns"] --> B["🧹 Step 1 - Cleaning<br/>drop CustomerID<br/>rename columns<br/>encode Gender 0/1"]
    B --> C["🔍 Step 2 - EDA<br/>histograms + KDE<br/>pairplot<br/>correlation heatmap"]
    C --> D["⚖️ Step 3 - StandardScaler<br/>mean 0, std 1<br/>on Age, Income, Score"]
    D --> E["🎯 Step 4 - Feature selection<br/>df_2f = Annual_Income<br/>+ Spending_Score"]
    E --> F1["🔵 Step 5 - K-Means<br/>Elbow k=1..10<br/>Silhouette k=2..10<br/>final k = 5"]
    E --> F2["🟢 Step 6 - Hierarchical<br/>Ward linkage<br/>dendrogram cut = 5"]
    E --> F3["🟠 Step 7 - DBSCAN<br/>4-NN k-distance plot<br/>eps grid search<br/>eps=0.5, min_samples=5"]
    F1 --> G["📏 Step 8 - Evaluation<br/>Silhouette<br/>Davies-Bouldin<br/>Calinski-Harabasz"]
    F2 --> G
    F3 --> G
    G --> H["💼 Business Insights<br/>5 named segments<br/>1 marketing action each<br/>deployment recommendation"]

    style A fill:#CC0000,color:#fff
    style H fill:#CC0000,color:#fff
    style F1 fill:#1982C4,color:#fff
    style F2 fill:#8AC926,color:#000
    style F3 fill:#FFCA3A,color:#000
```

**How to read the pipeline:** every arrow is a real code cell in
[`UL_PR1.ipynb`](https://github.com/DevanshiBachhote2007/Customer_segment/blob/main/UL_PR1.ipynb).
The data flows left-to-right: clean ➜ understand ➜ scale ➜ select features ➜ cluster with three
algorithms ➜ measure ➜ convert into business language.

---

## 🧪 Step-by-Step Methodology

### 5.1 Step 1 — Loading & cleaning the data

```python
import pandas as pd

df = pd.read_csv('Mall_Customers.csv')

# column names with spaces/$ are painful in code -> rename them
df = df.rename(columns={'Annual Income (k$)': 'Annual_Income',
                        'Spending Score (1-100)': 'Spending_Score'})

# CustomerID is just a serial number, it carries no information for clustering
df = df.drop('CustomerID', axis=1)

# Gender must be numeric for models: Male = 1, Female = 0
from sklearn.preprocessing import LabelEncoder
df['Gender'] = LabelEncoder().fit_transform(df['Gender'])
```

**Why each line exists:** `CustomerID` would add a fake "feature" that is unique for every row and
would distort distances; spaces and `$` in column names break attribute access; and every
scikit-learn estimator requires numeric input, hence the label encoding of `Gender`.

---

### 5.2 Step 2 — Exploratory Data Analysis (EDA)

EDA is done **before** clustering to answer three questions: *what do the features look like
individually? which feature pairs show visible groups? are any features redundant?*

#### Univariate distributions (histogram + KDE)

<p align="center"><img src="assets/eda_hist.png" width="95%"></p>

- **Age** is roughly bell-shaped, centred near 35–40: the mall's visitors are mostly working-age adults.
- **Annual_Income** is right-skewed: a bulk of 40–80 k$ customers with a thin tail of high earners.
- **Spending_Score** is **bimodal** (two humps near 20 and near 80) — the first hint that *low
  spenders* and *high spenders* really exist as separate groups. This is exactly the structure
  clustering algorithms are supposed to find.

#### Pairplot — where do the visible groups live?

<p align="center"><img src="assets/pairplot.png" width="80%"></p>

Scanning the pairplot, only the **Annual_Income vs Spending_Score** panel shows clear blobs of
points. Panels involving Age look like shapeless clouds. That single observation decides the whole
modelling strategy: cluster on income + spending score.

#### Correlation heatmap — any redundant features?

<p align="center"><img src="assets/heatmap.png" width="55%"></p>

All pairwise correlations are weak (|r| < 0.2), so **no feature is a linear copy of another** and
none can be safely deleted as redundant. Each feature carries its own information.

> 📌 **EDA conclusions:** (1) spending behaviour is bimodal, (2) income is skewed, (3) no redundant
> features, (4) the income–spending plane is the only view with visible groups → it becomes the
> clustering plane.

---

### 5.3 Step 3 — Feature scaling (why it is NOT optional)

K-Means, Ward-hierarchical and DBSCAN all compute **distances** between points. A distance adds up
the differences of every feature, so a feature with a bigger numeric range silently dominates the
whole calculation. StandardScaler removes this unfairness by converting every value into a
**z-score**:

$$z = \frac{x - \bar{x}}{s}$$

where $\bar{x}$ is the column mean and $s$ the column standard deviation. After scaling, every
feature has mean 0 and std 1.

```python
from sklearn.preprocessing import StandardScaler

sc = StandardScaler()
num_cols = ['Age', 'Annual_Income', 'Spending_Score']

df_scaled = df.copy()
df_scaled[num_cols] = sc.fit_transform(df[num_cols])   # Gender stays 0/1, no scaling needed
```

<p align="center"><img src="assets/scaling_demo.png" width="90%"></p>

The demo above uses toy data with one wide-range and one tiny-range feature: **same data, same
K-Means — only scaling differs**, and only the scaled run finds the true groups. On the mall data,
raw ranges are 15–137 (income) vs 1–99 (score) vs 18–70 (age) with different spreads, so scaling is
applied before any clustering.

---

### 5.4 Step 4 — Feature selection

```python
df_2f = df_scaled[['Annual_Income', 'Spending_Score']]
```

Two features are used for the primary models because:

1. the pairplot showed the only visible group structure lives in this pair;
2. two features can be plotted **directly in 2D** — no PCA needed to visualise the clusters;
3. an extension test (see [Results](#-results--business-insights)) showed that adding Age and
   Gender actually **lowers** the silhouette score (0.555 → 0.35): extra irrelevant dimensions blur
   the distance structure.

---

### 5.5 Step 5 — K-Means clustering

**Idea.** Represent each cluster by its centroid $\mu_j$. Points join the nearest centroid, then
every centroid moves to the mean of its members; repeat until stable. K-Means minimises the
**within-cluster sum of squares (inertia / WCSS)**:

$$J = \sum_{j=1}^{k} \sum_{x \in C_j} \lVert x - \mu_j \rVert^2 \qquad\qquad \mu_j = \frac{1}{|C_j|} \sum_{x \in C_j} x$$

#### Choosing k — Elbow Method

<p align="center"><img src="assets/elbow.png" width="70%"></p>

Inertia is plotted for k = 1…10. While k is below the true number of groups, each new cluster
removes a lot of distance (steep fall); after it, extra clusters only split already-good groups
(flat tail). **The bend — the elbow — is at k = 5.**

#### Choosing k — Silhouette Score

For every point, compare the mean distance to its own cluster, $a(i)$, with the mean distance to
the nearest *other* cluster, $b(i)$:

$$s(i) = \frac{b(i) - a(i)}{\max\{a(i),\, b(i)\}} \qquad -1 \le s(i) \le +1$$

<p align="center"><img src="assets/silhouette_concept.png" width="60%"></p>

- $s(i) \approx +1$ → point sits deep inside the right cluster
- $s(i) \approx 0$ → point is on the border of two clusters
- $s(i) < 0$ → point is probably in the wrong cluster

<p align="center"><img src="assets/silhouette.png" width="70%"></p>

The average silhouette over all points **peaks at k = 5**, independently confirming the elbow.

#### Final model & clusters

```python
kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
df['KMeans_Cluster'] = kmeans.fit_predict(df_2f)
```

<p align="center"><img src="assets/kmeans_clusters.png" width="75%"></p>

Five compact, well-separated groups appear, with centroids (black X) sitting in the middle of each.

---

### 5.6 Step 6 — Agglomerative Hierarchical Clustering

**Idea.** Start with n clusters (one per point) and repeatedly merge the **closest pair** until one
cluster remains. The merge history is drawn as a **dendrogram**; cutting the tree gives the final
clusters. "Closest pair" is defined by the **linkage rule**:

| Linkage | Distance between two clusters | Tendency |
|---|---|---|
| Single | closest point pair | chains / snakes, noise-sensitive |
| Complete | farthest point pair | very compact, outlier-sensitive |
| Average | mean of all pairs | balanced |
| **Ward** | merge that adds least within-cluster variance | compact, K-Means-like — **used here** |

Ward's merge cost for clusters A and B:

$$\Delta(A,B) = \frac{|A| \cdot |B|}{|A| + |B|} \, \lVert c_A - c_B \rVert^2$$

#### Dendrogram and the optimal cut

```python
from scipy.cluster.hierarchy import dendrogram, linkage
Z = linkage(df_2f, method='ward')
```

<p align="center"><img src="assets/dendrogram.png" width="85%"></p>

**How to read it:** each leaf is one customer; each U-join height is the distance at which two
groups merged; a long vertical line means a big gap between groups. A horizontal line drawn through
the tallest gap (height ≈ 6.9) crosses **5 branches → 5 clusters**, matching K-Means.

```python
from sklearn.cluster import AgglomerativeClustering
hier = AgglomerativeClustering(n_clusters=5, linkage='ward')
df['Hier_Cluster'] = hier.fit_predict(df_2f)
```

A crosstab of the two label columns shows the algorithms place **196 of 200 customers in the same
group** — expected, because Ward minimises the same variance objective as K-Means. The 4
disagreements are border points sitting in the gaps between blobs.

---

### 5.7 Step 7 — DBSCAN (density-based clustering)

**Idea.** A cluster is a **dense region** separated by sparse space. DBSCAN grows clusters outwards
from dense "core" points and honestly labels lonely points as **noise (label −1)** instead of
forcing them into a cluster.

<p align="center"><img src="assets/dbscan_concept.png" width="60%"></p>

| Term | Meaning |
|---|---|
| `eps` | radius of the neighbourhood circle around a point: $N_{\varepsilon}(p) = \{ q \mid d(p,q) \le \varepsilon \}$ |
| `min_samples` | points required inside that circle for the region to count as dense |
| Core point | ≥ min_samples points inside its eps-neighbourhood |
| Border point | not core itself, but inside a core's neighbourhood |
| Noise point | neither → label **−1** |

#### Choosing eps — the k-distance plot

<p align="center"><img src="assets/kdistance.png" width="70%"></p>

Every point's distance to its 4th nearest neighbour is sorted and plotted. Points inside dense
regions have small distances; points in gaps cause the sharp rise. **The knee (≈ 0.5) is the
recommended eps.**

#### Grid search over eps × min_samples

| eps | min_samples | clusters | noise | silhouette |
|---|---|---|---|---|
| 0.2 | 5 | 7 | 77 | 0.586 |
| 0.3 | 5 | 7 | 35 | 0.524 |
| 0.4 | 5 | 4 | 15 | 0.478 |
| **0.5** | **5** | **2** | **8** | 0.388 |
| 0.6 | 5 | 1 | 5 | – |

Small eps separates many groups but throws away dozens of customers as noise; large eps merges
everything. **eps = 0.5, min_samples = 5** (the knee value) keeps noise minimal at 8 points.

```python
from sklearn.cluster import DBSCAN
dbscan = DBSCAN(eps=0.5, min_samples=5)
df['DBSCAN_Cluster'] = dbscan.fit_predict(df_2f)
```

<p align="center"><img src="assets/dbscan_clusters.png" width="75%"></p>

**Honest observation:** at eps = 0.5 DBSCAN reports **2 dense groups + 8 noise points**, not 5.
That is not a failure — density simply supports two very dense regions here (the high-income /
high-spend corner and the merged middle), and DBSCAN refuses to invent extra clusters. It answers
*"where is the data dense?"* while K-Means answers *"split into k compact groups"*.

> 🌙 **When DBSCAN shines:** non-spherical shapes. On two-moons data K-Means cuts a straight line
> through the rings while DBSCAN follows the density perfectly:
> <p align="center"><img src="assets/shapes_demo.png" width="85%"></p>

---

### 5.8 Step 8 — Evaluating the clusters

Clustering has no true labels, so **internal metrics** measure geometry: compactness + separation.

| Metric | Formula | Better |
|---|---|---|
| Silhouette | mean of $s(i) = \frac{b(i)-a(i)}{\max\{a(i),b(i)\}}$ | **higher** (max 1) |
| Davies-Bouldin | $DB = \frac{1}{k}\sum_{i=1}^{k} \max_{j \ne i}\left(\frac{S_i + S_j}{M_{ij}}\right)$ | **lower** (min 0) |
| Calinski-Harabasz | $CH = \frac{B/(k-1)}{W/(n-k)}$ | **higher** |

($S_i$ = mean distance inside cluster i, $M_{ij}$ = distance between centroids i and j,
B = between-cluster dispersion, W = within-cluster dispersion. Noise points are excluded for DBSCAN.)

```python
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
```

| Algorithm | clusters | noise | Silhouette ⬆ | Davies-Bouldin ⬇ | Calinski-Harabasz ⬆ |
|---|---|---|---|---|---|
| **K-Means** | 5 | 0 | **0.555** | **0.572** | **248.65** |
| Hierarchical (Ward) | 5 | 0 | 0.554 | 0.578 | 244.41 |
| DBSCAN | 2 | 8 | 0.388 | 0.789 | 85.39 |

<p align="center"><img src="assets/metrics_bar.png" width="65%"></p>

K-Means and Ward are statistically tied (same objective family, round clusters). DBSCAN scores
lower because two clusters separate the plane less finely than five — a different question, not a
worse implementation.

---

## 📈 Results & Business Insights

### The five segments (K-Means profile table)

<p align="center"><img src="assets/segment_sizes.png" width="75%"></p>

| # | Segment name | Age | Income (k$) | Spending | n | One targeted marketing action |
|---|---|---|---|---|---|---|
| 0 | **Sensible middle class** | 42.7 | 55.3 | 49.5 | 81 | Family combo offers & festival campaigns to raise visit frequency of the biggest group |
| 1 | **High income, high spenders** | 32.7 | 86.5 | 82.1 | 39 | VIP loyalty card, free parking, early access to premium launches — protect the revenue engine |
| 2 | **Low income, high spenders** | 25.3 | 25.7 | 79.4 | 22 | Student discounts, easy EMI, Instagram/WhatsApp campaigns for young aggressive spenders |
| 3 | **Wealthy but low spenders** | 41.1 | 88.2 | 17.1 | 35 | Invitation-only luxury events & exclusive previews to convert income into spending |
| 4 | **Careful low spenders** | 45.2 | 26.3 | 20.9 | 23 | Discount coupons and value-for-money offers for price-sensitive visitors |

### Side-by-side comparison of the three algorithms

<p align="center"><img src="assets/comparison_3panel.png" width="100%"></p>

### Key findings

- ✅ **Elbow, silhouette and the dendrogram cut all agree on 5 segments** — three independent
  criteria, same answer.
- ✅ **K-Means and hierarchical clustering agree on 196/200 customers**; the most stable segments
  across *all three* algorithms are the two corner groups (high income + high spend, low income +
  low spend) because they are dense and far apart.
- ⚠️ **DBSCAN finds fewer, denser groups** and flags 8 border customers as noise — useful when
  outlier detection matters, less useful for fine marketing segmentation.
- 📉 **More features ≠ better:** clustering on all 4 scaled features drops silhouette from 0.555 to
  0.35, confirming the 2-feature plane as the right modelling choice.
- 🏆 **Deployment recommendation: K-Means** — fastest, most interpretable, and its saved centroids
  can assign a *brand-new* customer to a segment instantly. Use hierarchical when management wants
  the dendrogram story, DBSCAN when cluster shapes are unknown or outliers matter.

---

## ⚖️ Algorithm Comparison

| Property | K-Means | Hierarchical (Ward) | DBSCAN |
|---|---|---|---|
| Needs k in advance? | yes (elbow / silhouette) | no — cut the tree later | no — density decides |
| Parameters | k, init | linkage, cut height | eps, min_samples |
| Cluster shape assumed | spherical, similar size | spherical (Ward) | **any shape** |
| Outliers / noise | forced into clusters | merged early, distort tree | **labelled −1 automatically** |
| Speed | very fast O(n·k·t·p) | slow, O(n²) memory | fast O(n log n) with index |
| Extra output | centroids (instant scoring of new customers) | full hierarchy / dendrogram | noise flags |
| Biggest weakness | bad k or odd shapes | greedy, merges never undone | eps tuning, varying density |
| Best used when | large data, round groups, segments needed now | a hierarchy/presentation is needed | shapes unknown or outliers matter |

---

## 🗂️ Repository Structure

```
Customer_segment/
├── UL_PR1.ipynb                  # main notebook: all 7 tasks, executed clean (Restart & Run All)
├── UL_PR1.html                   # HTML export of the notebook
├── UL_PR1_Theory_Handbook.pdf    # 19-page theory companion (formulas, diagrams, viva Q&A)
├── PR 1.pdf                      # official question paper / rubric
├── Mall_Customers.csv            # dataset (200 rows, 5 columns)
├── requirements.txt              # pinned library versions
├── README.md                     # you are here
├── assets/                       # gifs + graphs used by this README
│   ├── header.gif  footer.gif
│   ├── eda_hist.png  pairplot.png  heatmap.png
│   ├── elbow.png  silhouette.png  kmeans_clusters.png
│   ├── dendrogram.png  dbscan_clusters.png  kdistance.png
│   ├── comparison_3panel.png  segment_sizes.png  metrics_bar.png
│   └── scaling_demo.png  shapes_demo.png  silhouette_concept.png  dbscan_concept.png
└── screenshots/                  # key plots saved as PNG for quick viewing
    ├── elbow.png  dendrogram.png  k_distance.png
    ├── kmeans_clusters.png  comparison_3panel.png
```

---

## 🚀 How to Run

```bash
# 1. clone the repository
git clone https://github.com/DevanshiBachhote2007/Customer_segment.git
cd Customer_segment

# 2. create an environment and install the pinned dependencies
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt

# 3. open the notebook (keep Mall_Customers.csv in the same folder)
jupyter notebook UL_PR1.ipynb
```

Then use **Kernel → Restart & Run All** — the notebook executes top to bottom with zero errors.

**requirements.txt**

```text
pandas==2.2.3
numpy==2.3.5
matplotlib==3.11.2
seaborn==0.13.2
scikit-learn==1.6.1
scipy==1.17.1
```

---

## 🎥 Video Explanation:- is on top buttons

---

## 📖 Theory Handbook

The repository includes **`UL_PR1_Theory_Handbook.pdf`** — a 19-page companion document containing
every concept used here with full derivations: supervised vs unsupervised, distance metrics,
scaling, K-Means / hierarchical / DBSCAN theory with diagrams, evaluation metrics, a full analysis
of this project's real numbers, and a **12-question viva quick reference**.

---

## ✅ PR 1 Rubric Coverage

| Rubric item | Where it lives |
|---|---|
| A1 – loading, rename, encode, scale, df_2f, scaling rationale | Notebook Tasks 1–2, this README §5.1–5.4 |
| A2 – elbow + silhouette, justified k, centroids, profile table + business meaning | Notebook Task 3, README §5.5 + Results |
| A3 – dendrogram + cut, Ward explanation, hierarchical scatter, K-Means comparison, profiles | Notebook Task 4, README §5.6 |
| A4 – k-distance plot, grid search table, DBSCAN + noise, 3-algorithm conceptual comparison | Notebook Task 5, README §5.7 |
| A5 – 3-panel figure, metrics table, business report, clean Restart & Run All | Notebook Tasks 6–7, README Results |
| B – video explanation | see [Video Explanation](#-video-explanation) |
| C – repo, README, screenshots, requirements, commits | this repository |

---

## 💡 Key Takeaways

1. **Scaling is not cosmetic** — distance-based algorithms cluster on whichever feature has the
   biggest numbers unless you standardise first.
2. **Never guess k** — elbow, silhouette and dendrogram cuts are three independent judges; when
   they agree (here: 5) the answer is trustworthy.
3. **Algorithms carry assumptions** — K-Means assumes round clusters, DBSCAN assumes density; the
   same data can honestly produce 5 segments or 2 depending on the question asked.
4. **Metrics guide, business decides** — silhouette 0.555 vs 0.554 is a tie; interpretability and
   actionability break the tie.
5. **Clustering only creates value when segments get names and actions** — five rows of means
   become five marketing campaigns.

---

## 👩‍💻 Author

**Devanshi Bachhote** · Red & White Skill Education · Unsupervised Learning PR 1
📧 Contact via GitHub: [@DevanshiBachhote2007](https://github.com/DevanshiBachhote2007)

<p align="center">
  <a href="#top">⬆ back to top</a>
</p>

<p align="center">
  <img src="assets/footer.gif" alt="animated footer" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Made_with-Python-3776AB?style=flat-square&logo=python&logoColor=white">
  <img src="https://img.shields.io/badge/Made_with-scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white">
  <img src="https://img.shields.io/badge/Made_with-Jupyter-F37626?style=flat-square&logo=jupyter&logoColor=white">
  <img src="https://img.shields.io/badge/⭐-Star_this_repo-CC0000?style=flat-square">
</p>

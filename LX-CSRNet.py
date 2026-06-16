# ============================================================
# LX-CSRNet
# Customer Retention Detection in Banking
# ============================================================

!pip -q install torch-geometric shap imbalanced-learn

import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd

from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score
from sklearn.metrics import recall_score, f1_score
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import kneighbors_graph

from imblearn.over_sampling import BorderlineSMOTE

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.nn import GATConv
from torch_geometric.data import Data

import shap

# ============================================================
# LOAD DATASET
# ============================================================

df = pd.read_csv("BankChurners.csv")

# target column
target_col = "Attrition_Flag"

df[target_col] = df[target_col].map({
    "Existing Customer":0,
    "Attrited Customer":1
})

# remove IDs
drop_cols = []

for c in df.columns:
    if "CLIENTNUM" in c.upper():
        drop_cols.append(c)

df = df.drop(columns=drop_cols)

# ============================================================
# PHASE 1
# DATA QUALITY ENHANCEMENT
# ============================================================

cat_cols = df.select_dtypes(include=['object']).columns.tolist()

for col in cat_cols:
    df[col] = pd.factorize(df[col])[0]

imputer = IterativeImputer(random_state=42)
df_imputed = pd.DataFrame(
    imputer.fit_transform(df),
    columns=df.columns
)

X = df_imputed.drop(target_col, axis=1)
y = df_imputed[target_col]

# Isolation Forest
iso = IsolationForest(
    contamination=0.02,
    random_state=42
)

mask = iso.fit_predict(X)

X = X[mask == 1]
y = y[mask == 1]

# Borderline SMOTE
smote = BorderlineSMOTE(random_state=42)

X,y = smote.fit_resample(X,y)

# ============================================================
# PHASE 2
# BANKING FEATURE INTELLIGENCE
# ============================================================

X["Financial_Stability_Score"] = (
    X["Credit_Limit"] /
    (X["Avg_Open_To_Buy"]+1)
)

X["Asset_Strength_Score"] = (
    X["Total_Trans_Amt"] /
    (X["Credit_Limit"]+1)
)

X["Income_Balance_Ratio"] = (
    X["Avg_Utilization_Ratio"] *
    X["Credit_Limit"]
)

X["Loyalty_Index"] = (
    X["Months_on_book"] *
    X["Total_Relationship_Count"]
)

X["Customer_Longevity"] = (
    X["Months_on_book"]
)

X["Engagement_Duration"] = (
    X["Contacts_Count_12_mon"] +
    X["Months_Inactive_12_mon"]
)

X["Product_Utilization"] = (
    X["Total_Relationship_Count"] *
    X["Avg_Utilization_Ratio"]
)

X["Service_Dependency"] = (
    X["Total_Trans_Ct"] /
    (X["Total_Relationship_Count"]+1)
)

X["Banking_Penetration"] = (
    X["Total_Amt_Chng_Q4_Q1"]
)

X["Activity_Intensity"] = (
    X["Total_Trans_Ct"] *
    X["Total_Trans_Amt"]
)

X["Retention_Engagement"] = (
    X["Total_Revolving_Bal"] *
    X["Total_Trans_Ct"]
)

# ============================================================
# FFIN
# ============================================================

numeric_cols = X.columns

for i in range(10):
    c1 = numeric_cols[i]
    c2 = numeric_cols[i+1]

    X[f"FFIN_{i}"] = X[c1] * X[c2]

# ============================================================
# SCALING
# ============================================================

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

X_train,X_test,y_train,y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ============================================================
# PHASE 3
# VAE + SATISFACTION LEARNING
# ============================================================

class VAE(nn.Module):

    def __init__(self,input_dim,latent_dim=32):
        super().__init__()

        self.fc1 = nn.Linear(input_dim,128)

        self.mu = nn.Linear(128,latent_dim)
        self.logvar = nn.Linear(128,latent_dim)

        self.fc2 = nn.Linear(latent_dim,128)
        self.fc3 = nn.Linear(128,input_dim)

    def encode(self,x):
        h = F.relu(self.fc1(x))
        return self.mu(h),self.logvar(h)

    def reparameterize(self,mu,logvar):
        std = torch.exp(0.5*logvar)
        eps = torch.randn_like(std)
        return mu + eps*std

    def decode(self,z):
        h = F.relu(self.fc2(z))
        return self.fc3(h)

    def forward(self,x):
        mu,logvar = self.encode(x)
        z = self.reparameterize(mu,logvar)
        return self.decode(z),mu,logvar,z

vae = VAE(X_train.shape[1])

optimizer = torch.optim.Adam(
    vae.parameters(),
    lr=0.001
)

train_tensor = torch.FloatTensor(X_train)

for epoch in range(50):

    recon,mu,logvar,z = vae(train_tensor)

    recon_loss = F.mse_loss(recon,train_tensor)

    kl_loss = -0.5*torch.mean(
        1+logvar-mu.pow(2)-logvar.exp()
    )

    loss = recon_loss + 0.001*kl_loss

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

with torch.no_grad():

    _,_,_,latent_train = vae(
        torch.FloatTensor(X_train)
    )

    _,_,_,latent_test = vae(
        torch.FloatTensor(X_test)
    )

LSI_train = latent_train
LSI_test = latent_test

# ============================================================
# PHASE 4
# CUSTOMER GRAPH
# ============================================================

A = kneighbors_graph(
    X_train,
    n_neighbors=10,
    mode='connectivity'
)

edge_index = np.array(A.nonzero())

edge_index = torch.LongTensor(edge_index)

# ============================================================
# PHASE 5
# LIGHTWEIGHT GAT
# ============================================================

graph_data = Data(
    x=torch.FloatTensor(X_train),
    edge_index=edge_index
)

class GATModel(nn.Module):

    def __init__(self,input_dim):
        super().__init__()

        self.gat1 = GATConv(
            input_dim,
            32,
            heads=2
        )

        self.gat2 = GATConv(
            64,
            16,
            heads=1
        )

    def forward(self,data):

        x = self.gat1(
            data.x,
            data.edge_index
        )

        x = F.elu(x)

        x = self.gat2(
            x,
            data.edge_index
        )

        return x

gat = GATModel(X_train.shape[1])

graph_embedding = gat(graph_data)

# ============================================================
# PHASE 6
# CAUSAL MEDIATION
# ============================================================

latent_dim = 32

graph_embedding = graph_embedding[:len(LSI_train)]

fusion = torch.cat([
    graph_embedding,
    LSI_train
],dim=1)

class MediationTransformer(nn.Module):

    def __init__(self,input_dim):
        super().__init__()

        self.attn = nn.MultiheadAttention(
            input_dim,
            num_heads=4,
            batch_first=True
        )

    def forward(self,x):

        x = x.unsqueeze(1)

        out,_ = self.attn(
            x,x,x
        )

        return out.squeeze(1)

med = MediationTransformer(
    fusion.shape[1]
)

MR_train = med(fusion)

# ============================================================
# PHASE 7
# RETENTION PREDICTION
# ============================================================

class LXCSRNet(nn.Module):

    def __init__(self,input_dim):

        super().__init__()

        self.fc1 = nn.Linear(
            input_dim,
            128
        )

        self.fc2 = nn.Linear(
            128,
            64
        )

        self.fc3 = nn.Linear(
            64,
            1
        )

    def forward(self,x):

        r = F.relu(self.fc1(x))

        x = F.relu(self.fc2(r))

        x = x + r[:,:64]

        return torch.sigmoid(
            self.fc3(x)
        )

model = LXCSRNet(
    MR_train.shape[1]
)

criterion = nn.BCELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

y_tensor = torch.FloatTensor(
    y_train.values
).unsqueeze(1)

for epoch in range(100):

    pred = model(MR_train)

    loss = criterion(
        pred,
        y_tensor
    )

    optimizer.zero_grad()

    loss.backward()

    optimizer.step()

# ============================================================
# TEST
# ============================================================

with torch.no_grad():

    graph_test = graph_embedding.mean(
        dim=0
    ).repeat(
        len(LSI_test),
        1
    )

    fusion_test = torch.cat([
        graph_test,
        LSI_test
    ],dim=1)

    MR_test = med(
        fusion_test
    )

    probs = model(
        MR_test
    )

    preds = (
        probs > 0.5
    ).int().numpy()

acc = accuracy_score(
    y_test,
    preds
)

prec = precision_score(
    y_test,
    preds
)

rec = recall_score(
    y_test,
    preds
)

f1 = f1_score(
    y_test,
    preds
)

auc = roc_auc_score(
    y_test,
    probs.numpy()
)

print("\n===== LX-CSRNet Results =====")
print("Accuracy :",round(acc*100,2))
print("Precision:",round(prec*100,2))
print("Recall   :",round(rec*100,2))
print("F1 Score :",round(f1*100,2))
print("AUC      :",round(auc*100,2))

# ============================================================
# PHASE 8
# SHAP EXPLAINABILITY
# ============================================================

explainer = shap.Explainer(
    lambda x:
    model(
        torch.FloatTensor(x)
    ).detach().numpy(),
    MR_test[:100].numpy()
)

shap_values = explainer(
    MR_test[:100].numpy()
)

shap.summary_plot(
    shap_values,
    MR_test[:100].numpy()
)

print("\nLX-CSRNet Completed Successfully")
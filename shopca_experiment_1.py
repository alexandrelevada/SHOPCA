#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""

SHOPCA: Shape Operator Based Principal Component Analysis for Unsupervised Metric Learning

Python script to reproduce the first set of computational experiments of the paper

@author: Alexandre L. M. Levada

"""

# Imports
import sys
import time
import warnings
import umap
import numpy as np
import scipy as sp
import matplotlib.pyplot as plt
import sklearn.datasets as skdata
import sklearn.neighbors as sknn
from sklearn.neighbors import NearestNeighbors
from itertools import combinations
from numpy import log
from numpy import trace
from numpy import dot
from numpy import sqrt
from numpy import exp
from numpy import eye
from numpy.linalg import det
from numpy.linalg import inv
from numpy.linalg import norm
from scipy.spatial.distance import cosine
from sklearn import preprocessing
from sklearn import metrics
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.cluster import SpectralClustering
from sklearn.cluster import AgglomerativeClustering
from sklearn.cluster import HDBSCAN
from sklearn.preprocessing import LabelEncoder
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split


# To avoid unnecessary warning messages
warnings.simplefilter(action='ignore')

#####################################################################
# Computa as curvaturas de todas as amostras no conjunto de treino
#####################################################################
def Average_Shape_Operator(dados, k):
    n = dados.shape[0]
    m = dados.shape[1]
    # Primeira forma fundamental
    I = np.zeros((m, m))
    Squared = np.zeros((m, m))
    ncol = (m*(m-1))//2
    Cross = np.zeros((m, ncol))
    # Segunda forma fundamental
    II = np.zeros((m, m))
    S = np.zeros((m, m))
    avg_S = np.zeros((m, m))    
    # Build KNN without dense adjacency
    nbrs = NearestNeighbors(n_neighbors=k, algorithm='auto').fit(dados)
    knn_indices = nbrs.kneighbors(return_distance=False)
    # Loop principal (percorre cada uma das amostras)
    for i in range(n):       
        indices = knn_indices[i]
        # Cálculo da matriz de covariâncias
        amostras = dados[indices]
        ni = len(indices)
        if ni > 1:
            I = np.cov(amostras.T)
        else:
            I = np.eye(m)      # para tratar vértices isolados no grafo
        # Cálculo dos autovetores
        v, w = np.linalg.eig(I)
        # Ordena os autovalores
        ordem = v.argsort()
        # Seleciona os autovetores em ordem decrescente
        Wpca = w[:, ordem[::-1]]
        # Cálculo da segunda forma fundamental
        for j in range(0, m):
            Squared[:, j] = Wpca[:, j]**2
        col = 0
        for j in range(0, m):
            for l in range(j, m):
                if j != l:
                    Cross[:, col] = Wpca[:, j]*Wpca[:, l]
                    col += 1
        # Adiciona uma coluna de 1's
        Wpca = np.column_stack((np.ones(m), Wpca))
        Wpca = np.hstack((Wpca, Squared))
        Wpca = np.hstack((Wpca, Cross))        
        Q = Wpca
        # Discarta as primeiras m colunas de Q
        H = Q[:, (m+1):]
        II = np.dot(H, H.T)
        S = -np.dot(II, I).real
        avg_S += S
    return avg_S/n

# Optional function to normalize the curvatures to the interval [a, b]
def normalize_curvatures(curv, a, b):
    k = a + (b - a)*(curv - curv.min())/(curv.max() - curv.min())
    return k

# Regular PCA implementation
def myPCA(dados, d):
    # Eigenvalues and eigenvectors of the covariance matrix
    v, w = np.linalg.eig(np.cov(dados.T))
    # Sort the eigenvalues
    ordem = v.argsort()
    # Select the d eigenvectors associated to the d largest eigenvalues
    maiores_autovetores = w[:, ordem[-d:]]
    # Projection matrix
    Wpca = maiores_autovetores
    # Linear projection into the 2D subspace
    novos_dados = np.dot(Wpca.T, dados.T)
    # Trasformed data    
    return novos_dados

# Curvature-Aware PCA implementation
def SHOPCA(dados, d, nn, alpha):
    # Number of samples
    n = dados.shape[0]
    # Compute the average shape operator
    S = Average_Shape_Operator(dados, nn)
    # Compute the covariance 
    cov_matrix = np.cov(dados.T)
    # Compte the regularized covariance matrix
    weighted_cov = cov_matrix + alpha*S
    # Eigenvalues and eigenvectors of the covariance matrix
    v, w = np.linalg.eig(weighted_cov)
    # Sort the eigenvalues
    ordem = v.argsort()
    # Select the d eigenvectors associated to the d largest eigenvalues
    maiores_autovetores = w[:, ordem[-d:]]
    # Projection matrix
    Wpca = maiores_autovetores
    # Linear projection into the 2D subspace
    novos_dados = np.dot(Wpca.T, dados.T)
    # Trasformed data    
    return novos_dados

'''
Clustering algortihms
'''
def Clustering(dados, target):
    # Number of clusters
    c = len(np.unique(target))
    # Apply clustering algorithm
    clustering = AgglomerativeClustering(n_clusters=c, linkage='complete').fit(dados)
    #clustering = KMeans(n_clusters=c, random_state=42).fit(dados)
    #clustering = SpectralClustering(n_clusters=c).fit(dados)
    #clustering = HDBSCAN(min_cluster_size=10).fit(dados)
    # Computes metrics
    ari = metrics.adjusted_rand_score(target, clustering.labels_)
    mi = metrics.normalized_mutual_info_score(target, clustering.labels_)
    fm = metrics.fowlkes_mallows_score(target, clustering.labels_)
    vm = metrics.v_measure_score(target, clustering.labels_)
    return [ari, mi, fm, vm]


# Plota gráficos de dispersão para o caso 2D
def PlotaDados(dados, labels, metodo):
    # Number of classes
    nclass = len(np.unique(labels))
    # Define colors
    if nclass > 11:
        cores = ['black', 'gray', 'silver', 'whitesmoke', 'rosybrown', 'firebrick', 'red', 'darksalmon', 'sienna', 'sandybrown', 'bisque', 'tan', 'moccasin', 'floralwhite', 'gold', 'darkkhaki', 'lightgoldenrodyellow', 'olivedrab', 'chartreuse', 'palegreen', 'darkgreen', 'seagreen', 'mediumspringgreen', 'lightseagreen', 'paleturquoise', 'darkcyan', 'darkturquoise', 'deepskyblue', 'aliceblue', 'slategray', 'royalblue', 'navy', 'blue', 'mediumpurple', 'darkorchid', 'plum', 'm', 'mediumvioletred', 'palevioletred']
        np.random.shuffle(cores)
    else:
        cores = ['blue', 'red', 'cyan', 'black', 'orange', 'magenta', 'green', 'darkkhaki', 'brown', 'purple', 'salmon']
    # Make plot
    plt.figure(10)
    for i in range(nclass):
        indices = np.where(labels==i)[0]        
        cor = cores[i]
        plt.scatter(dados[indices, 0], dados[indices, 1], c=cor, marker='.')
    # Save file
    nome_arquivo = metodo + '.png'
    plt.title(metodo+' clusters')
    plt.savefig(nome_arquivo)
    plt.close()

#############################################
#              Data loading
#############################################
X = skdata.load_iris()
#X = skdata.load_wine()
#X = skdata.load_digits()
#X = skdata.fetch_openml(name='thyroid-new', version=1)
#X = skdata.fetch_openml(name='Smartphone-Based_Recognition_of_Human_Activities', version=1)
#X = skdata.fetch_openml(name='diggle_table_a2', version=1)
#X = skdata.fetch_openml(name='satimage', version=1)
#X = skdata.fetch_openml(name='mfeat-zernike', version=1)
#X = skdata.fetch_openml(name='mfeat-karhunen', version=1)
#X = skdata.fetch_openml(name='mfeat-fourier', version=1)
#X = skdata.fetch_openml(name='mfeat-factors', version=1)
#X = skdata.fetch_openml(name='mfeat-pixel', version=1)
#X = skdata.fetch_openml(name='waveform-5000', version=1)
#X = skdata.fetch_openml(name='isolet', version=1)
#X = skdata.fetch_openml(name='optdigits', version=1)
#X = skdata.fetch_openml(name='pendigits', version=1)
#X = skdata.fetch_openml(name='semeion', version=1)
#X = skdata.fetch_openml(name='mnist_784', version=1)
#X = skdata.fetch_openml(name='Fashion-MNIST', version=1)
#X = skdata.fetch_openml(name='Kuzushiji-MNIST', version=1)
#X = skdata.fetch_openml(name='cardiotocography', version=1)
#X = skdata.fetch_openml(name='cnae-9', version=1)
#X = skdata.fetch_openml(name='JapaneseVowels', version=1)
#X = skdata.fetch_openml(name='segment', version=1)
#X = skdata.fetch_openml(name='Indian_pines', version=1)
#X = skdata.fetch_openml(name='letter', version=1)
#X = skdata.fetch_openml(name='wap.wc', version=1)
#X = skdata.fetch_openml(name='texture', version=1)
#X = skdata.fetch_openml(name='USPS', version=1)
#X = skdata.fetch_openml(name='coil-20', version=1)

dados = X['data']
target = X['target']

# Set the alpha parameter value (to found the best value, we performed a simple search in the set [1, 5, 10, 25, 100])
if 'details' in X.keys():
    match X['details']['name']:
        case 'mnist_784' | 'Kuzushiji-MNIST' | 'Fashion-MNIST':
            dados, _, target, _ = train_test_split(dados, target, train_size=0.1, random_state=42)
            alpha = 10
        case 'thyroid-new' | 'Smartphone-Based_Recognition_of_Human_Activities' | 'diggle_table_a2' | 'satimage' | 'mfeat-karhunen' | 'pendigits' | 'cardiotocography' | 'JapaneseVowels' | 'letter' | 'wap.wc' | 'texture':
            alpha = 100
        case 'optdigits':
            alpha = 25
        case 'semeion':
            alpha = 5
        case 'cnae-9':
            alpha = 1
        case _:
            alpha = 10
else:
    if 'iris_dataset' in X['DESCR']:
        alpha = 100
    elif 'wine_dataset' in X['DESCR']:
        alpha = 1
    elif 'digits_dataset' in X['DESCR']:
        alpha = 10

n = dados.shape[0]
m = dados.shape[1]
c = len(np.unique(target))
# Number of neighbors
nn = round(np.log(n))

print('N = ', n)
print('M = ', m)
print('C = %d' %c)
print('K = %d' %nn)

# Reduce dimensionality to allow curvature computation in high-dimensional data
if m > 100:
    dados = PCA(n_components=min(100, n)).fit_transform(dados)
    n, m = dados.shape

# To deal with sparse matrices
if type(dados) == sp.sparse._csr.csr_matrix:
    dados = dados.todense()
    dados = np.asarray(dados)
else:
    # Convert labels to integers
    if not isinstance(dados, np.ndarray):
        cat_cols = dados.select_dtypes(['category']).columns
        dados[cat_cols] = dados[cat_cols].apply(lambda x: x.cat.codes)
        # Convert to numpy
        dados = dados.to_numpy()
le = LabelEncoder()
le.fit(target)
target = le.transform(target)

# Remove nan's
dados = np.nan_to_num(dados)

# Data standardization (to deal with variables having different units/scales)
dados = preprocessing.scale(dados)

############# PCA 
dados_pca = myPCA(dados, 2)

############ CA-PCA
inicio = time.time()
dados_shopca = SHOPCA(dados, 2, nn, alpha)
fim = time.time()

#%%%%%%%%%%% Clustering
L_pca = Clustering(dados_pca.T.real, target)
L_shopca = Clustering(dados_shopca.T.real, target)

print('\nRegular PCA')
print('ARI = ', L_pca[0])
print('MI = ', L_pca[1])
print('FM = ', L_pca[2])
print('VM = ', L_pca[3])
print()

print('Shape Operator Based PCA')
print('ARI = ', L_shopca[0])
print('MI = ', L_shopca[1])
print('FM = ', L_shopca[2])
print('VM = ', L_shopca[3])
print('\nElapsed time = ', (fim - inicio))
print()

# Plot results
if c < 12:
    PlotaDados(dados_pca.T, target, 'PCA')
    PlotaDados(dados_shopca.T, target, 'SHOPCA')

#print(str(L_pca[0])+'\t'+str(L_pca[1])+'\t'+str(L_pca[2])+'\t'+str(L_pca[3])+'\t'+str(L_wpca[0])+'\t'+str(L_wpca[1])+'\t'+str(L_wpca[2])+'\t'+str(L_wpca[3]))
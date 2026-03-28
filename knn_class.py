#!/usr/bin/env python3
"""knn_class - K-Nearest Neighbors classifier."""
import sys,math,random
from collections import Counter
def dist(a,b):return math.sqrt(sum((x-y)**2 for x,y in zip(a,b)))
def knn(train_X,train_y,query,k=3):
    dists=sorted(((dist(query,x),y) for x,y in zip(train_X,train_y)))
    neighbors=[y for _,y in dists[:k]];return Counter(neighbors).most_common(1)[0][0]
def accuracy(train_X,train_y,test_X,test_y,k=3):
    correct=sum(1 for x,y in zip(test_X,test_y) if knn(train_X,train_y,x,k)==y)
    return correct/len(test_y)
if __name__=="__main__":
    random.seed(42);train_X=[];train_y=[];test_X=[];test_y=[]
    for label,(cx,cy) in enumerate([(0,0),(5,5),(10,0)]):
        for _ in range(30):train_X.append((cx+random.gauss(0,1),cy+random.gauss(0,1)));train_y.append(label)
        for _ in range(10):test_X.append((cx+random.gauss(0,1),cy+random.gauss(0,1)));test_y.append(label)
    for k in[1,3,5,7]:print(f"  k={k}: accuracy={accuracy(train_X,train_y,test_X,test_y,k):.1%}")

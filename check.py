import sys
from pathlib import Path
import os
train_path="./dataset/aviliable/AEL/"
label_path="./dataset/CFD/label"

train_name=[]
count=0
for file_name in sorted(os.listdir(train_path)):
    train_name.append(file_name[:-4])
    #print(file_name[:-4])
    count+=1

print(count)

label_name=[]
for file_name in sorted(os.listdir(label_path)):
    label_name.append(file_name[:-4])

if len(train_name)!=len(label_name):
    print("数量不匹配")

with open('./check.txt','w',encoding='utf-8') as f:

    for i in range(len(train_name)):
        
        if train_name[i]!=label_name[i]:
            #print(f"index:{i}")

            f.write(f"index:{i}")
            f.write('\n')
            f.write(train_name[i])
            f.write('\n')
            f.write(label_name[i])
            f.write('\n')
            f.write("***********************************")
            f.write('\n')
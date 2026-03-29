# ==========================================
# K-Means 聚类实战任务：奶茶店市场细分
# 任务目标：读取数据 -> 画出散点图 -> 用肘部法找最佳K值 -> 跑K-Means分类 -> 画出分类结果
# ==========================================
import os
os.environ["LOKY_MAX_CPU_COUNT"] = "4"
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
import random
from scipy.spatial import distance


# 设置画图时的中文字体，防止中文显示成小方块
plt.rcParams['font.sans-serif'] =['SimHei']  # Windows用黑体
plt.rcParams['axes.unicode_minus'] = False    # 正常显示负号


def load_data(filepath):
    """
    第一步：读取数据

    1. 使用 pandas 读取 filepath 对应的 CSV 文件。
    2. 把文件里的 '价格' 和 '口碑打分' 这两列提取出来，转成可以计算的二维数组（或 DataFrame）。
    3. 返回这个数据。
    """
    # TODO: 在这里写读取数据的代码

    df_original = pd.read_csv('bubble_tea_data.csv', header=1,names=['col1', 'col2'])
    df_copy = df_original.copy()

    df_copy = df_copy.dropna()#消除空白项
    df_copy = df_copy.drop_duplicates()#消去重复项
    df_copy = df_copy[(df_copy['col1'] > 0) & (df_copy['col1'] <= 100) &
            (df_copy['col2'] >= 1) & (df_copy['col2'] <= 5)]##筛选特定项
    return df_copy


def plot_raw_data(data):
    """
    第二步：看看刚拿到的原始数据长什么样
    
    1. 把数据的第一列（价格）当做 X 轴，第二列（口碑）当做 Y 轴。
    2. 用 matplotlib 画一个散点图（scatter）。
    3. 给 X 轴和 Y 轴加上中文标签。
    4. 把图显示出来（plt.show()）。
    """
    # TODO: 在这里写画原始散点图的代码
    plt.scatter(data['col1'], data['col2'],s=20)
    plt.xlabel('价格')
    plt.ylabel('评分')
    plt.grid(True)

    plt.show()


def find_best_k_using_elbow(data, max_k):
    """
    第三步：用“肘部法”寻找最佳的分类数量 K
    
    1. 创建一个空的列表，用来记录每次分类的“误差总和”（inertia）。
    2. 写一个 for 循环，让 K 的值从 1 变到 max_k（比如 1 到 10）。
    3. 在循环里，每次都用当前的 K 值去训练 KMeans 模型。
    4. 把模型自动算好的误差总和（.inertia_ 属性）追加到列表里。
    5. 循环结束后，画出折线图。横轴是 K 的值，纵轴是误差总和。
    6. 观察折线图，找到那个像“胳膊肘”一样的拐点！
    """
    # TODO: 在这里写肘部法的循环和画图代码
    see_list = []
    for k in range(1, max_k):
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(data)
        see_list.append(kmeans.inertia_)
    plt.plot(range(1, max_k), see_list,linestyle='-', marker='o', markerfacecolor='blue', markersize=10)
    plt.xlabel('K')
    plt.ylabel('Inertia')
    plt.grid(True)
    print("正在显示肘部图:")
    plt.show()


def run_kmeans_and_get_results(data, best_k):
    """
    第四步：用你决定的最佳 K 值，正式给奶茶店分类！
    1. 实例化一个 KMeans 模型，告诉它你要分 best_k 类。
    2. 把 data 喂给模型进行训练，并得出每家店的分类结果（也就是每家店属于 0, 1, 2 哪个队伍）。
    3. 获取模型算出来的最终的“中心代表”的位置（.cluster_centers_ 属性）。
    4. 把【每家店的分类标签】和【中心代表的位置】作为结果返回。
    """
    # TODO: 在这里写 K-Means 核心训练代码
    # 1. 实例化模型
    kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)

    # 2. 训练并得到标签（fit_predict 一步完成）
    labels = kmeans.fit_predict(data)  # labels 就是每家店的分类结果

    # 3. 获取聚类中心
    centroids = kmeans.cluster_centers_

    # 4. 返回结果
    return labels, centroids



def plot_final_clusters(data, labels, centroids):
    """
    第五步：画出最终的分类结果图
    1. 画出所有奶茶店的散点图，并根据 labels 给不同队伍的店涂上不同的颜色（提示：用 scatter 的 c 参数）。
    2. 把 centroids（中心代表）也画在图上，最好用显眼一点的形状和颜色（比如红色的五角星或大红叉），让人一眼就能看到队伍的中心在哪。
    3. 显示图表。
    """
    # TODO: 在这里写画最终分类图的代码
    plt.figure(figsize=(8, 6))

    # 1. 绘制所有样本点，按类别分配不同颜色
    scatter = plt.scatter(data['col1'], data['col2'], c=labels, cmap='Set1',
                          s=50, alpha=0.7, edgecolors='k', linewidth=0.5)

    # 2. 绘制聚类中心（用红色大星星标记）
    plt.scatter(centroids[:, 0], centroids[:, 1], c='red', marker='*',
                s=300, label='中心')


    # 4. 添加标签和标题
    plt.xlabel('价格', fontsize=12)
    plt.ylabel('评分', fontsize=12)
    plt.title('K-Means结果', fontsize=14)
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.show()


# ==========================================
# 主程序入口：
# ==========================================
if __name__ == '__main__':
    # 文件名已经给出
    csv_file = 'bubble_tea_data.csv'
    # TODO: 请按照以下逻辑，依次调用上面你写好的函数：


    # 1. 调用 load_data 读取数据
    df = load_data(csv_file)
    # 2. 调用 plot_raw_data 看看原始数据分布
    plot_raw_data(df)
    # 3. 调用 find_best_k_using_elbow，最多试到 K=10，看看拐点（肘部）是几？
    find_best_k_using_elbow(df,10)
    # 4. 假设你看完图，决定把数据分成 3 类（设置 best_k = 3）
    best_k = 2
    #    调用 run_kmeans_and_get_results 获取每个店的标签和最终代表的位置
    labels,centroids = run_kmeans_and_get_results(df, best_k)
    # 5. 调用 plot_final_clusters 把漂亮的分类图画出来，大功告成！
    plot_final_clusters(df, labels, centroids)

    # (在这里写你的主执行逻辑代码)
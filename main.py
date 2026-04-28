import os
import cv2
import numpy as np
import threading
import multiprocessing
from urllib import request
from PIL import Image
from skimage.metrics import structural_similarity as ssim
import imghdr

# 确保存储目录存在
os.makedirs('./getHead', exist_ok=True)
os.makedirs('./target', exist_ok=True)

# 存储可能的匹配结果
possible_matches = []
lock = threading.Lock()  # 用于线程安全操作


def preprocess_image(img_path, target_size=(100, 100)):
    """图像预处理：统一尺寸、去噪、标准化"""
    try:
        # 读取图像，支持多种格式
        img = cv2.imread(img_path)
        if img is None:
            return None

        # 统一尺寸
        img = cv2.resize(img, target_size)

        # 轻微去噪（保留细节的同时减少噪声）
        img = cv2.GaussianBlur(img, (3, 3), 0)

        # 转换为RGB格式（统一色彩空间）
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # 标准化像素值到[0,1]
        return img / 255.0
    except Exception as e:
        print(f"图像处理错误: {e}")
        return None


def calculate_features(img):
    """提取多种图像特征用于匹配"""
    if img is None:
        return None

    features = {}

    # 1. 均值哈希
    gray = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    gray = cv2.resize(gray, (64, 64))  # 更大的哈希尺寸提高精度
    avg = np.mean(gray)
    features['ahash'] = (gray > avg).astype(int).flatten()

    # 2. 感知哈希
    dct = cv2.dct(np.float32(gray) / 255.0)
    dct_roi = dct[:32, :32]  # 取DCT系数的左上角区域（保留低频信息）
    avg_dct = np.mean(dct_roi)
    features['phash'] = (dct_roi > avg_dct).astype(int).flatten()

    # 3. 颜色直方图（HSV空间，对光照不敏感）
    hsv = cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2HSV)
    hist_h = cv2.calcHist([hsv], [0], None, [180], [0, 180])
    hist_s = cv2.calcHist([hsv], [1], None, [256], [0, 256])
    hist_v = cv2.calcHist([hsv], [2], None, [256], [0, 256])
    features['color_hist'] = np.concatenate([cv2.normalize(hist_h, hist_h).flatten(),
                                             cv2.normalize(hist_s, hist_s).flatten(),
                                             cv2.normalize(hist_v, hist_v).flatten()])

    # 4. 结构相似性准备（需要原图）
    features['img'] = img

    return features


def compare_features(target_feats, test_feats):
    """多特征综合比较"""
    if target_feats is None or test_feats is None:
        return 0.0

    # 1. 均值哈希相似度
    ahash_diff = np.sum(target_feats['ahash'] != test_feats['ahash'])
    ahash_sim = 1 - (ahash_diff / len(target_feats['ahash']))

    # 2. 感知哈希相似度
    phash_diff = np.sum(target_feats['phash'] != test_feats['phash'])
    phash_sim = 1 - (phash_diff / len(target_feats['phash']))

    # 3. 颜色直方图相似度（巴氏距离）
    hist_sim = cv2.compareHist(target_feats['color_hist'],
                               test_feats['color_hist'],
                               cv2.HISTCMP_BHATTACHARYYA)
    hist_sim = 1 - hist_sim  # 转换为相似度（0-1）

    # 4. 结构相似性指数
    ssim_sim = ssim((target_feats['img'] * 255).astype(np.uint8),
                    (test_feats['img'] * 255).astype(np.uint8),
                    channel_axis=2,
                    data_range=255)

    # 加权综合评分（根据重要性调整权重）
    weights = {
        'ahash': 0.15,
        'phash': 0.25,
        'hist': 0.2,
        'ssim': 0.4
    }

    total_sim = (ahash_sim * weights['ahash'] +
                 phash_sim * weights['phash'] +
                 hist_sim * weights['hist'] +
                 ssim_sim * weights['ssim'])

    return total_sim * 100  # 转换为百分比


def fetch_qq_avatar(qq_number, save_path):
    """获取QQ头像并验证有效性"""
    try:
        url = f'http://q1.qlogo.cn/g?b=qq&nk={qq_number}&s=100'
        response = request.urlopen(url, timeout=10)

        # 检查响应头判断头像是否存在
        headers = dict(response.getheaders())
        if 'X-Delay' not in headers:
            return False

        # 保存图像
        with open(save_path, 'wb') as f:
            f.write(response.read())

        # 验证图像完整性
        if imghdr.what(save_path) not in ['jpg', 'jpeg', 'png']:
            os.remove(save_path)
            return False

        return True
    except Exception as e:
        # print(f"获取头像失败 {qq_number}: {e}")
        return False


def worker(task_id, start_qq, end_qq, target_features, result_file):
    """工作线程：处理指定范围的QQ号"""
    current_qq = start_qq
    while current_qq <= end_qq:
        try:
            # 生成临时文件名
            temp_path = f'./getHead/temp_{task_id}.jpg'

            # 获取头像
            if not fetch_qq_avatar(current_qq, temp_path):
                current_qq += 1
                continue

            # 预处理和特征提取
            img = preprocess_image(temp_path)
            test_features = calculate_features(img)
            if test_features is None:
                current_qq += 1
                continue

            # 计算相似度
            similarity = compare_features(target_features, test_features)

            # 输出进度
            remaining = end_qq - current_qq
            print(f"线程 {task_id}\t剩余: {remaining} 次\tQQ: {current_qq}\t相似度: {similarity:.2f}%")

            # 保存高相似度结果
            if similarity > 70:  # 较高阈值，减少后续筛选工作量
                with lock:
                    possible_matches.append((current_qq, similarity))
                    with open(result_file, 'a', encoding='utf-8') as f:
                        f.write(f"QQ: {current_qq}\t相似度: {similarity:.2f}%\n")

            current_qq += 1

        except Exception as e:
            print(f"线程 {task_id} 处理 {current_qq} 时出错: {e}")
            current_qq += 1
        finally:
            # 清理临时文件
            if os.path.exists(temp_path):
                os.remove(temp_path)


def run_search(start_qq, end_qq, target_image_path, result_file='matches.txt'):
    """启动搜索流程"""
    # 预处理目标图像并提取特征
    target_img = preprocess_image(target_image_path)
    if target_img is None:
        print("无法处理目标图像，请检查文件是否存在且格式正确")
        return

    target_features = calculate_features(target_img)
    if target_features is None:
        print("无法提取目标图像特征")
        return

    # 清空之前的结果文件
    with open(result_file, 'w', encoding='utf-8') as f:
        f.write("QQ头像匹配结果（按相似度降序）：\n\n")

    # 计算线程数量和分配任务范围
    thread_count = multiprocessing.cpu_count() * 2  # 适中的线程数，避免请求过于频繁
    qq_range = end_qq - start_qq + 1
    qq_per_thread = max(1, qq_range // thread_count)

    threads = []
    for i in range(thread_count):
        thread_start = start_qq + i * qq_per_thread
        thread_end = min(end_qq, thread_start + qq_per_thread - 1)

        # 最后一个线程处理剩余的QQ号
        if i == thread_count - 1:
            thread_end = end_qq

        if thread_start > thread_end:
            break

        thread = threading.Thread(
            target=worker,
            args=(i, thread_start, thread_end, target_features, result_file)
        )
        threads.append(thread)
        thread.start()
        print(f"启动线程 {i}，处理范围: {thread_start} - {thread_end}")

    # 等待所有线程完成
    for thread in threads:
        thread.join()

    # 按相似度排序并输出最终结果
    possible_matches.sort(key=lambda x: x[1], reverse=True)
    with open(result_file, 'a', encoding='utf-8') as f:
        f.write("\n排序后的结果：\n")
        for qq, sim in possible_matches:
            f.write(f"QQ: {qq}\t相似度: {sim:.2f}%\n")

    print("\n搜索完成！结果已保存到", result_file)
    print("Top 100 匹配结果：")
    for i, (qq, sim) in enumerate(possible_matches[:100]):
        print(f"{i + 1}. QQ: {qq}\t相似度: {sim:.2f}%")


if __name__ == "__main__":
    # 配置参数
    TARGET_IMAGE = "./target/target.jpg"  # 目标头像路径
    START_QQ = 1441200000  # 起始QQ号
    END_QQ = 1441300000  # 结束QQ号
    RESULT_FILE = "qq_matches.txt"  # 结果文件

    # 检查目标图像是否存在
    if not os.path.exists(TARGET_IMAGE):
        print(f"目标图像 {TARGET_IMAGE} 不存在，请将截图保存到该路径")
    else:
        run_search(START_QQ, END_QQ, TARGET_IMAGE, RESULT_FILE)
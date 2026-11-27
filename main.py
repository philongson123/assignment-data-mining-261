import pandas as pd
import numpy as np
import os
import warnings
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from scipy.sparse import hstack

warnings.filterwarnings('ignore')

def auto_detect_delimiter(filepath):
    """Đọc dòng đầu tiên để tự động đoán xem file đang dùng dấu phẩy hay chấm phẩy."""
    with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
        first_line = f.readline()
        return ';' if first_line.count(';') > first_line.count(',') else ','

def safe_read_csv(filepath, expected_cols, has_header=True):
    """
    Trình đọc chống lỗi tuyệt đối. Đọc từng dòng văn bản thô, tự sửa lỗi chia cột 
    do dấu phân cách lọt vào nội dung bài báo, đảm bảo không bao giờ bị crash hay mất dòng.
    """
    delimiter = auto_detect_delimiter(filepath)
    data = []
    
    with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            
            parts = line.split(delimiter)
            
            # Nếu dòng bị băm thành quá nhiều cột (dư dấu phẩy/chấm phẩy trong tiêu đề)
            if len(parts) > expected_cols:
                # Gom tất cả phần dư thừa nối lại vào cột thứ 2 (cột Tiêu đề - title)
                diff = len(parts) - expected_cols
                merged_title = delimiter.join(parts[1 : 2 + diff])
                parts = [parts[0], merged_title] + parts[2 + diff :]
            
            # Nếu dòng bị thiếu thông tin (thiếu tác giả, năm...)
            elif len(parts) < expected_cols:
                parts.extend([''] * (expected_cols - len(parts)))
                
            data.append(parts)
            
    if has_header:
        df = pd.DataFrame(data[1:], columns=data[0])
        # Thiết lập lại tên cột chuẩn cho tập train
        df.columns = ['id', 'title', 'venue', 'year', 'authors', 'doi', 'Label'][:expected_cols]
        return df
    else:
        df = pd.DataFrame(data)
        # Thiết lập lại tên cột chuẩn cho tập test
        df.columns = ['id', 'title', 'venue', 'year', 'authors', 'doi'][:expected_cols]
        return df

def main():
    print("1. Đang tải và tiền xử lý dữ liệu bằng trình đọc chống lỗi...")
    
    # Kiểm tra tên tệp chính xác trên hệ điều hành Mac (phân biệt chữ hoa chữ thường)
    test_filename = 'Test.csv' if os.path.exists('Test.csv') else 'test.csv'
    
    # Đọc train.csv (chuẩn có 7 cột và có dòng tiêu đề)
    train_df = safe_read_csv('train.csv', expected_cols=7, has_header=True)
    
    # Đọc Test.csv (chuẩn có 6 cột và KHÔNG có dòng tiêu đề)
    test_df = safe_read_csv(test_filename, expected_cols=6, has_header=False)

    print(f"   => Kích thước Train thực tế: {train_df.shape}")
    print(f"   => Kích thước Test thực tế:  {test_df.shape}")

    if 'id' not in test_df.columns:
        print("LỖI NGHIÊM TRỌNG: Không thiết lập được cột 'id' cho tập test.")
        return
        
    test_ids = test_df['id'].copy()

    # Hàm làm sạch dữ liệu
    def preprocess_metadata(df):
        text_columns = ['title', 'venue', 'authors', 'doi']
        for col in text_columns:
            if col in df.columns:
                df[col] = df[col].fillna('').astype(str)
            else:
                df[col] = ''
        
        # Ép chuẩn cột năm (year)
        if 'year' in df.columns:
            df['year'] = pd.to_numeric(df['year'], errors='coerce').fillna(0)
            df['year'] = df['year'].apply(lambda x: str(int(x)) if x != 0 else '')
        else:
            df['year'] = ''
        
        # Ghép siêu dữ liệu
        df['combined_features'] = (df['title'] + " " + 
                                   df['venue'] + " " + 
                                   df['year'] + " " + 
                                   df['authors'] + " " + 
                                   df['doi'])
        
        df['combined_features'] = df['combined_features'].str.replace(r'\s+', ' ', regex=True).str.strip()
        return df

    train_df = preprocess_metadata(train_df)
    test_df = preprocess_metadata(test_df)
    
    # Chuyển đổi nhãn (Label) về số, nếu lỗi hoặc trống thì điền tạm 3
    train_df['Label'] = pd.to_numeric(train_df['Label'], errors='coerce').fillna(3)
    y_train = train_df['Label'].values 

    print("2. Đang xây dựng bộ đặc trưng TF-IDF...")
    tfidf = TfidfVectorizer(stop_words='english', max_features=5000, ngram_range=(1, 2))
    X_train_tfidf = tfidf.fit_transform(train_df['combined_features'])
    X_test_tfidf = tfidf.transform(test_df['combined_features'])

    print("3. Đang thực hiện Phân cụm (Clustering)...")
    n_clusters = 15
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    train_distances = kmeans.fit_transform(X_train_tfidf)
    test_distances = kmeans.transform(X_test_tfidf)

    X_train_final = hstack([X_train_tfidf, train_distances])
    X_test_final = hstack([X_test_tfidf, test_distances])

    print("4. Đang huấn luyện mô hình Hồi quy (Random Forest)...")
    rf_model = RandomForestRegressor(n_estimators=300, max_depth=25, random_state=42, n_jobs=-1)
    rf_model.fit(X_train_final, y_train)

    print("5. Đang dự đoán và xuất kết quả (Quy đổi về số nguyên 0-5)...")
    predicted_labels = rf_model.predict(X_test_final)

    # Đưa các bài có nhãn kém về điểm 0, giữ lại những bài đáng đọc
    priority_scores = np.where(predicted_labels < 1.6, 0.0, predicted_labels)
    
    # Làm tròn điểm thành số nguyên từ 0 tới 5 như bạn yêu cầu
    priority_scores_int = np.clip(np.round(priority_scores), 0, 5).astype(int)

    submission = pd.DataFrame({
        'id': test_ids,
        'priority': priority_scores_int
    })
    
    submission.to_csv('submission.csv', index=False)
    print("\n✅ HOÀN TẤT! File 'submission.csv' đã sẵn sàng với đúng 596 bài báo.")

if __name__ == '__main__':
    main()
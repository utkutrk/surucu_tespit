import os
from ultralytics import YOLO

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    yaml_path = os.path.join(base_dir, "datasets", "nesneler", "data.yaml")
    
    if not os.path.exists(yaml_path):
        print(f"[HATA] data.yaml bulunamadı: {yaml_path}")
        return

    # Mutlak yolları güncelle
    with open(yaml_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    with open(yaml_path, 'w', encoding='utf-8') as f:
        for line in lines:
            if line.startswith('train:'):
                f.write(f"train: {os.path.join(base_dir, 'datasets', 'nesneler', 'train', 'images')}\n")
            elif line.startswith('val:'):
                f.write(f"val: {os.path.join(base_dir, 'datasets', 'nesneler', 'valid', 'images')}\n")
            elif line.startswith('test:'):
                f.write(f"test: {os.path.join(base_dir, 'datasets', 'nesneler', 'test', 'images')}\n")
            else:
                f.write(line)

    print("\n[BİLGİ] TEST: Nesneler modeli eğitimi başlatılıyor...")
    # 'yolov8s' (Small) kullanıyoruz. Daha az veriyle daha akıllı öğrenir.
    model = YOLO('yolov8s.pt') 
    
    results = model.train(
        data=yaml_path,
        epochs=50,      # Çok az veri olduğu için epoch'u 100'e çıkardım.
        imgsz=640,       
        batch=16,
        project='runs',
        name='nesneler_model',
        device='0',
        workers=0,
        
        # --- VERİ ÇOĞALTMA (DATA AUGMENTATION) AYARLARI ---
        # Az veriyi binlerce veriye dönüştürecek o sihirli ayarlar
        degrees=20.0,         # %20'ye kadar döndür (Farklı açılar için)
        translate=0.2,        # %20 sağa/sola/yukarı/aşağı kaydır
        scale=0.6,            # %60 büyüt/küçült 
        shear=5.0,            # Perspektif bozulması
        perspective=0.001,    # Çarpraz bakış açıları
        fliplr=0.5,           # %50 yatay çevir (Sağ/sol konsol farkını yok eder)
        mosaic=1.0,           # 4 resmi birleştirip tek resim yapar (Çok önemli!)
        mixup=0.3,            # İki resmi üst üste bindirir 
        copy_paste=0.3,       # Nesneleri kopyalayıp başka yerlere yapıştırır
        erasing=0.5           # Resmin bazı yerlerini rastgele kapatır (Gizlenen parçaları bulması için)
    )
    
    import shutil
    weights_dir = os.path.join(base_dir, 'weights')
    os.makedirs(weights_dir, exist_ok=True)
    
    save_dir = getattr(model.trainer, 'save_dir', '')
    if save_dir:
        best_pt_path = os.path.join(save_dir, 'weights', 'best.pt')
        target_pt_path = os.path.join(weights_dir, 'nesneler_model.pt')
        
        if os.path.exists(best_pt_path):
            shutil.copy2(best_pt_path, target_pt_path)
            print(f"\n[BAŞARILI] En iyi model '{target_pt_path}' konumuna kaydedildi!")
        else:
            print(f"\n[HATA] Eğitilmiş model dosyası bulunamadı: {best_pt_path}")
    else:
        print("\n[HATA] model.trainer.save_dir okunamadı.")

if __name__ == "__main__":
    main()

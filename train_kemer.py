import os
from ultralytics import YOLO
import yaml

def update_yaml_paths(yaml_path, dataset_dir):
    with open(yaml_path, 'r', encoding='utf-8') as file:
        data = yaml.safe_load(file)
    
    data['train'] = os.path.join(dataset_dir, 'train', 'images').replace('\\', '/')
    data['val'] = os.path.join(dataset_dir, 'valid', 'images').replace('\\', '/')
    if 'test' in data:
        data['test'] = os.path.join(dataset_dir, 'test', 'images').replace('\\', '/')
        
    with open(yaml_path, 'w', encoding='utf-8') as file:
        yaml.dump(data, file, sort_keys=False)
    
    print(f"[BİLGİ] {yaml_path} mutlak yollar ile güncellendi.")

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_dir = os.path.join(base_dir, 'datasets', 'kemer')
    yaml_path = os.path.join(dataset_dir, 'data.yaml')
    
    if not os.path.exists(dataset_dir):
        print(f"[HATA] Veri seti klasörü bulunamadı: {dataset_dir}")
        print("Lütfen veri setinizi 'datasets/kemer' klasörüne yüklediğinizden emin olun.")
        return
        
    update_yaml_paths(yaml_path, dataset_dir)
    
    print("\n[BİLGİ] TEST: Sadece Kemer modeli eğitimi başlatılıyor...")
    model = YOLO('yolov8s.pt') 
    
    results = model.train(
        data=yaml_path,
        epochs=50,               # 25 epoch boyunca gelişme olmazsa (ezber başlarsa) eğitimi erken durdur
        imgsz=416,
        batch=16,
        project='runs',
        name='kemer_model',
        device='0',
        workers=0,            # Bellek hatasını (WinError 1455) önlemek için 0 kalmalı

    )
    
    import shutil
    weights_dir = os.path.join(base_dir, 'weights')
    os.makedirs(weights_dir, exist_ok=True)
    
    save_dir = model.trainer.save_dir
    best_pt_path = os.path.join(save_dir, 'weights', 'best.pt')
    target_pt_path = os.path.join(weights_dir, 'kemer_model.pt')
    
    if os.path.exists(best_pt_path):
        shutil.copy(best_pt_path, target_pt_path)
        print(f"\n[BİLGİ] Kemer Test modeli eğitimi tamamlandı!")
        print(f"Model şuraya kaydedildi: {target_pt_path}")
    else:
        print("\n[HATA] Eğitim tamamlandı ancak best.pt bulunamadı.")

if __name__ == '__main__':
    main()

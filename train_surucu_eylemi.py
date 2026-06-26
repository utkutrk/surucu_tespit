import os
from ultralytics import YOLO

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    yaml_path = os.path.join(base_dir, "datasets", "surucu_eylemi", "data.yaml")
    
    if not os.path.exists(yaml_path):
        print(f"[HATA] data.yaml bulunamadı: {yaml_path}")
        return

    # Mutlak yolları güncelle
    with open(yaml_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    with open(yaml_path, 'w', encoding='utf-8') as f:
        for line in lines:
            if line.startswith('train:'):
                f.write(f"train: {os.path.join(base_dir, 'datasets', 'surucu_eylemi', 'train', 'images')}\n")
            elif line.startswith('val:'):
                f.write(f"val: {os.path.join(base_dir, 'datasets', 'surucu_eylemi', 'valid', 'images')}\n")
            elif line.startswith('test:'):
                f.write(f"test: {os.path.join(base_dir, 'datasets', 'surucu_eylemi', 'test', 'images')}\n")
            else:
                f.write(line)

    print("\n[BİLGİ] TEST: Sürücü Eylemi modeli eğitimi başlatılıyor...")
    model = YOLO('yolov8s.pt') 
    
    results = model.train(
        data=yaml_path,
        epochs=50,               # Davranış modelleri için biraz daha fazla epoch
        imgsz=640,               # Çeşitli boyutlardaki görseller için standart 640
        batch=16,
        project='runs',
        name='surucu_eylemi_model',
        device='0',
        workers=0
    )
    
    import shutil
    weights_dir = os.path.join(base_dir, 'weights')
    os.makedirs(weights_dir, exist_ok=True)
    
    save_dir = getattr(model.trainer, 'save_dir', '')
    if save_dir:
        best_pt_path = os.path.join(save_dir, 'weights', 'best.pt')
        target_pt_path = os.path.join(weights_dir, 'surucu_eylemi_model.pt')
        
        if os.path.exists(best_pt_path):
            shutil.copy2(best_pt_path, target_pt_path)
            print(f"\n[BAŞARILI] En iyi model '{target_pt_path}' konumuna kaydedildi!")
        else:
            print(f"\n[HATA] Eğitilmiş model dosyası bulunamadı: {best_pt_path}")
    else:
        print("\n[HATA] model.trainer.save_dir okunamadı.")

if __name__ == "__main__":
    main()


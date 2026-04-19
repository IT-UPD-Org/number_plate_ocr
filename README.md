# PDU Number Plate OCR

OCR nhan dang bien so xe cho du an gui xe cua CLB IT PDU - duoc viet bang Rust, su dung mo hinh YOLOv11 va ONNX Runtime.

## Tong quan

Chuong trinh hoat dong nhu mot subprocess nhan anh qua stdin, thuc hien:
1. Detect vi tri bien so xe trong anh bang model detect.onnx
2. OCR tung ky tu tren bien so bang model ocr.onnx
3. Tra ve ket qua duoi dang JSON qua stdout

Ho tro ca bien so 1 dong va 2 dong. Cac bien so duoc xu ly song song bang Rayon.

## Cau truc project

pdu_number_plate_ocr/
├── src/
│   ├── main.rs              # Entry point, vong lap doc stdin
│   └── yolov11/
│       ├── mod.rs           # Logic inference, NMS, doc bien so
│       ├── detect.onnx      # Model YOLOv11 detect bien so
│       ├── detect.txt       # Label cho detect model (lp)
│       ├── ocr.onnx         # Model YOLOv11 OCR ky tu
│       └── ocr.txt          # Danh sach ky tu nhan dang
├── Cargo.toml
└── Cargo.lock

## Yeu cau he thong

- Rust 1.85+ (edition 2024)
- ONNX Runtime (duoc quan ly tu dong boi crate ort)

## Cai dat & Build

cargo build --release

File binary sau khi build se nam tai target/release/ocr-nuber-plate

## Cach su dung

Chuong trinh doc du lieu tu stdin theo giao thuc sau:

### Giao thuc stdin

Moi yeu cau gom 2 phan gui lien tiep:

Dong metadata (ket thuc bang newline):
{processing_id}|{image_size_in_bytes}

Du lieu anh (binary):
Binary image bytes voi dung so byte da khai bao trong metadata.

- processing_id: chuoi dinh danh yeu cau
- image_size_in_bytes: kich thuoc anh tinh bang byte
- Anh co the la JPEG, PNG hoac bat ky dinh dang nao ho tro boi crate image

### Ket qua stdout (JSON)

{"plates": [{"x1": 120.5, "y1": 80.3, "x2": 340.1, "y2": 160.7, "label": "51G12345", "confidence": 0.95}], "processing_id": "request-001"}

Luu y: Cac bien so duoc xu ly tren cac thread rieng biet, thu tu output co the khong theo thu tu nhan. Hay dung processing_id de ghep ket qua.

## Dependencies

- ort: ONNX Runtime binding cho Rust
- yolo-rs: Tien ich xu ly tensor cho YOLO
- image: Doc & xu ly anh
- ndarray: Xu ly tensor da chieu
- rayon: Xu ly song song (parallel)
- serde / serde_json: Serialize ket qua sang JSON

## Thuat toan doc bien so

1. Model detect xac dinh vung chua bien so voi nguong IoU 0.7 va confidence 0.5.
2. Moi vung bien so duoc crop ra va dua vao model OCR de nhan dang tung ky tu.
3. Ham read_plate sap xep cac ky tu theo vi tri (trai sang phai), tu dong phan biet bien so 1 dong hay 2 dong.
4. Ket qua tra ve la chuoi bien so hoan chinh (7-10 ky tu).

## Giay phep

Du an noi bo cua CLB IT PDU - Truong Dai hoc Phan Thiet.

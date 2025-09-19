mod yolov11;

use std::io::Read;
use std::sync::Arc;
use std::thread;
use serde::Serialize;
use crate::yolov11::{Model, YoloResult};

#[derive(Serialize, Debug)]
struct DetectionResult {
    plates: Vec<YoloResult>,
    processing_id: String,
}

fn image_processing(image: Vec<u8>, model: Arc<Model>, prosesing_id: &str) {
    let img = image::load_from_memory(&image).unwrap();
    let detections = model.get_plates(&img);
    let result = DetectionResult {
        plates: detections,
        processing_id: prosesing_id.to_string(),
    };
    let serialized = serde_json::to_string(&result).unwrap();
    println!("{}", serialized);
}

fn main() {
    ort::init()
        .commit()
        .expect("Failed to initialize ONNX Runtime with the specified execution providers");
    let model = Arc::new(Model::load_model());
    let mut readstd = std::io::stdin();
    loop {
        let mut meta_data = String::new();
        let read_result = readstd.read_line(&mut meta_data);
        let meta_data_trimmed = meta_data.trim().to_string();
        if let Err(e) = read_result {
            eprintln!("Failed to read meta data: {}", e);
            continue;
        }
        let split_meta: Vec<&str> = meta_data_trimmed.split('|').collect();
        if split_meta.len() != 2 {
            eprintln!("Invalid meta data format: {}", meta_data_trimmed);
            continue;
        }
        let prosesing_id = split_meta[0];
        let size: usize = match split_meta[1].parse() {
            Ok(s) => s,
            Err(e) => {
                eprintln!("Invalid image size: {}", e);
                continue;
            }
        };
        let mut image_bytes = vec![0; size];
        if let Err(e) = readstd.read_exact(&mut image_bytes) {
            eprintln!("Failed to read image bytes: {}", e);
            continue;
        }
        thread::spawn({
            let model = Arc::clone(&model);
            let prosesing_id = prosesing_id.to_string();
            move || {
                image_processing(image_bytes, model, &prosesing_id);
            }
        });
    }
}
use image::DynamicImage;
use ndarray::{Axis, s};
use ort::inputs;
use ort::session::InMemorySession;
use ort::value::TensorRef;
use rayon::prelude::*;
use serde::Serialize;
use std::sync::Arc;
use yolo_rs::error::YoloError;
use yolo_rs::{BoundingBox, YoloEntityOutput, YoloInputView};


pub struct ModalSession<'a> {
    core: &'a mut InMemorySession<'a>,
    labels: &'a Vec<String>,
}

pub struct Model {
    detect_label: Vec<String>,
    ocr_label: Vec<String>,
    detect_bytes: Arc<[u8]>,
    ocr_bytes: Arc<[u8]>,
}

#[derive(Serialize, Debug)]
pub struct YoloResult {
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
    pub label: String,
    pub confidence: f32,
}

impl Model {
    pub fn load_model() -> Self {
        let detect_bytes: Arc<[u8]> = Arc::from(include_bytes!("detect.onnx").to_vec().into_boxed_slice());
        let ocr_bytes: Arc<[u8]> = Arc::from(include_bytes!("ocr.onnx").to_vec().into_boxed_slice());
        let detect_label = include_str!("detect.txt").lines().map(|s| s.to_string()).collect();
        let ocr_label = include_str!("ocr.txt").lines().map(|s| s.to_string()).collect();
        Model {
            detect_label,
            ocr_label,
            detect_bytes,
            ocr_bytes,
        }
    }

    pub fn get_plates(&self, img: &DynamicImage) -> Vec<YoloResult> {
        let input_tensor = yolo_rs::image_to_yolo_input_tensor(img);
        let mut detect_session = ort::session::Session::builder()
            .unwrap()
            .commit_from_memory_directly(&self.detect_bytes)
            .unwrap();
        let detect_outputs = inference(
            &mut ModalSession {
                core: &mut detect_session,
                labels: &self.detect_label,
            },
            0.7,
            0.5,
            input_tensor.view(),
        ).unwrap();
        let ocr_label_ref = &self.ocr_label;
        let ocr_bytes_ref = &self.ocr_bytes;
        detect_outputs.par_iter()
            .filter_map(|output| {
                let img_crop = img.crop_imm(
                    output.bounding_box.x1 as u32,
                    output.bounding_box.y1 as u32,
                    (output.bounding_box.x2 - output.bounding_box.x1) as u32,
                    (output.bounding_box.y2 - output.bounding_box.y1) as u32,
                );
                let input_ocr = yolo_rs::image_to_yolo_input_tensor(&img_crop);
                let mut ocr_session = ort::session::Session::builder()
                    .unwrap()
                    .commit_from_memory_directly(ocr_bytes_ref)
                    .unwrap();
                let ocr_results = inference(
                    &mut ModalSession {
                        core: &mut ocr_session,
                        labels: ocr_label_ref,
                    },
                    0.7,
                    0.5,
                    input_ocr.view()
                ).ok()?;
                let plate = read_plate(&ocr_results)?;
                Some(YoloResult {
                    x1: output.bounding_box.x1,
                    y1: output.bounding_box.y1,
                    x2: output.bounding_box.x2,
                    y2: output.bounding_box.y2,
                    label: plate,
                    confidence: output.confidence,
                })
            }).collect()
    }
}

pub fn inference(
    model: &mut ModalSession,
    iou_threshold: f32,
    probability_threshold: f32,
    YoloInputView {
        tensor_view,
        raw_width,
        raw_height,
    }: YoloInputView,
) -> Result<Vec<YoloEntityOutput>, YoloError> {
    fn intersection(box1: &BoundingBox, box2: &BoundingBox) -> f32 {
        (box1.x2.min(box2.x2) - box1.x1.max(box2.x1))
            * (box1.y2.min(box2.y2) - box1.y1.max(box2.y1))
    }

    fn union(box1: &BoundingBox, box2: &BoundingBox) -> f32 {
        ((box1.x2 - box1.x1) * (box1.y2 - box1.y1)) + ((box2.x2 - box2.x1) * (box2.y2 - box2.y1))
            - intersection(box1, box2)
    }

    fn non_maximum_suppression(
        mut boxes: Vec<YoloEntityOutput>,
        iou_threshold: f32,
    ) -> Vec<YoloEntityOutput> {
        // Early return if no boxes are provided
        if boxes.is_empty() {
            return Vec::new();
        }

        // Sort boxes by confidence descending using sort_unstable_by for better performance
        boxes.sort_unstable_by(|a, b| b.confidence.total_cmp(&a.confidence));

        let mut result = Vec::with_capacity(boxes.len());

        // Iterate through each box and select it if it doesn't overlap significantly with already selected boxes
        for current in boxes.into_iter() {
            // Check if the current box has a high IoU with any box in the result
            // Using `iter().all()` ensures we short-circuit on the first overlap found
            if result.iter().all(|selected: &YoloEntityOutput| {
                let iou = intersection(&selected.bounding_box, &current.bounding_box)
                    / union(&selected.bounding_box, &current.bounding_box);
                iou < iou_threshold
            }) {
                result.push(current);
            }
        }

        result.shrink_to_fit();

        result
    }

    // Run YOLOv8 inference
    let inputs = inputs!["images" => TensorRef::from_array_view(tensor_view).map_err(YoloError::OrtInputError)?];
    let outputs = model.core.run(inputs).map_err(YoloError::OrtInferenceError)?;
    let output = outputs["output0"]
        .try_extract_array::<f32>()
        .map_err(YoloError::OrtExtractSensorError)?
        .reversed_axes();
    let output = output.slice(s![.., .., 0]);
    // Turn the output tensor into bounding boxes
    let boxes = output
        .axis_iter(Axis(0))
        .filter_map(|row| {
            let (class_id, prob) = row
                .iter()
                .skip(4) // skip bounding box coordinates
                .enumerate()
                .map(|(index, value)| (index, *value))
                .reduce(|accum, row| if row.1 > accum.1 { row } else { accum })
                .filter(|(_, prob)| *prob >= probability_threshold)?;

            let label = model.labels[class_id].clone();

            let xc = row[0_usize] / 640. * (raw_width as f32);
            let yc = row[1_usize] / 640. * (raw_height as f32);
            let w = row[2_usize] / 640. * (raw_width as f32);
            let h = row[3_usize] / 640. * (raw_height as f32);

            Some(YoloEntityOutput {
                bounding_box: BoundingBox {
                    x1: xc - w / 2.,
                    y1: yc - h / 2.,
                    x2: xc + w / 2.,
                    y2: yc + h / 2.,
                },
                label: label.parse().unwrap(),
                confidence: prob,
            })
        })
        .collect::<Vec<YoloEntityOutput>>();

    // Perform non-maximum suppression (NMS)
    Ok(non_maximum_suppression(boxes, iou_threshold))
}

pub fn linear_equation(x1: f32, y1: f32, x2: f32, y2: f32) -> (f32, f32) {
    let b = y1 - (y2 - y1) * x1 / (x2 - x1);
    let a = (y1 - b) / x1;
    (a, b)
}

pub fn check_point_linear(x: f32, y: f32, x1: f32, y1: f32, x2: f32, y2: f32) -> bool {
    let (a, b) = linear_equation(x1, y1, x2, y2);
    let y_pred = a * x + b;
    (y_pred - y).abs() <= 3.0
}

fn read_plate(results: &[YoloEntityOutput]) -> Option<String> {
    let n = results.len();
    if !(7..=10).contains(&n) {
        return None;
    }
    // Compute centers and labels as references, no clones
    let mut centers: Vec<_> = results.iter().map(|ocr| {
        let bb = &ocr.bounding_box;
        ((bb.x1 + bb.x2) * 0.5, (bb.y1 + bb.y2) * 0.5, ocr.label.as_str())
    }).collect();
    if centers.is_empty() {
        return None;
    }
    // Find leftmost and rightmost points in one pass
    let (l_point, r_point) = centers.iter().fold((centers.first().unwrap(), centers.first().unwrap()), |(l, r), c| {
        let l = if c.0 < l.0 { c } else { l };
        let r = if c.0 > r.0 { c } else { r };
        (l, r)
    });
    let dx = (l_point.0 - r_point.0).abs();
    // Fast check for one-line: all points close to the line
    let is_one_line = dx < f32::EPSILON || centers.iter().all(|ct| check_point_linear(ct.0, ct.1, l_point.0, l_point.1, r_point.0, r_point.1));
    let y_mean = (centers.iter().map(|c| c.1).sum::<f32>() / n as f32) as i32;
    let mut license_plate = String::with_capacity(n * 2 + 1); // preallocate
    if is_one_line {
        centers.sort_unstable_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        centers.iter().for_each(|&(_, _, label)| license_plate.push_str(label));
    } else {
        let (mut line_1, mut line_2): (Vec<_>, Vec<_>) = centers.into_iter().partition(|c| c.1 as i32 <= y_mean);
        line_1.sort_unstable_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        line_2.sort_unstable_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        line_1.iter().for_each(|&(_, _, label)| license_plate.push_str(label));
        line_2.iter().for_each(|&(_, _, label)| license_plate.push_str(label));
    }
    Some(license_plate)
}

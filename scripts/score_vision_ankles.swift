// Run from the project root. Score Apple's independent detector on the same images.
import Foundation
import ImageIO
import Vision

let root = URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
let out = root.appendingPathComponent("experiments/pose_identity_v1")
let labels = try String(contentsOf: out.appendingPathComponent("ankle_review.csv"), encoding: .utf8)
var lines = ["shot,frame,left_x,left_y,right_x,right_y"]
for line in labels.split(separator: "\n").dropFirst() {
    let parts = line.split(separator: ",")
    let shot = String(parts[0])
    guard let frame = Int(parts[1]) else { continue }
    var values = ["","","",""]
    let url = URL(fileURLWithPath: CommandLine.arguments[1]).appendingPathComponent("\(shot)_\(frame).png")
    do {
        let request = VNDetectHumanBodyPoseRequest()
        try VNImageRequestHandler(url: url).perform([request])
        if let pose = request.results?.first {
            let points = try [pose.recognizedPoint(.leftAnkle),pose.recognizedPoint(.rightAnkle)]
            if points.allSatisfy({ $0.confidence > 0 }) {
                values = points.flatMap { [String(Double($0.location.x)*216), String((1-Double($0.location.y))*384)] }
            }
        }
    } catch {
        FileHandle.standardError.write(Data("\(shot) \(frame) \(error)\n".utf8))
    }
    lines.append(([shot,String(frame)] + values).joined(separator: ","))
}
try (lines.joined(separator: "\n")+"\n").write(to: out.appendingPathComponent("apple_ankles.csv"), atomically: true, encoding: .utf8)

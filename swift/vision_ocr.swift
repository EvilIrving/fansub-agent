import CoreGraphics
import Dispatch
import Foundation
import ImageIO
import Vision

struct OCRLine: Codable {
    let text: String
    let confidence: Double
    let box: [Double]
}

struct OCRResult: Codable {
    let file: String
    let w: Int
    let h: Int
    let lines: [OCRLine]
}

func printUsage() {
    let msg = """
    Usage:
      vision-ocr [--langs ko-KR,en-US] --list <files.txt> --out <out.jsonl>
      vision-ocr [--langs ko-KR,en-US] --image <image.jpg>
      vision-ocr <files.txt> <out.jsonl> [ko-KR,en-US]
    """
    FileHandle.standardError.write(Data((msg + "\n").utf8))
}

func recognizeImage(path: String, langs: [String], customWords: [String]) -> OCRResult {
    let url = URL(fileURLWithPath: path)
    guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
          let cgImg = CGImageSourceCreateImageAtIndex(src, 0, nil)
    else {
        return OCRResult(file: path, w: 0, h: 0, lines: [])
    }
    let w = cgImg.width
    let h = cgImg.height

    var recognized: [OCRLine] = []
    let req = VNRecognizeTextRequest { request, _ in
        guard let obsList = request.results as? [VNRecognizedTextObservation] else { return }
        for obs in obsList {
            guard let top = obs.topCandidates(1).first else { continue }
            let txt = top.string.trimmingCharacters(in: .whitespacesAndNewlines)
            if txt.isEmpty { continue }
            let bb = obs.boundingBox
            let x1 = Double(bb.origin.x) * Double(w)
            let x2 = Double(bb.origin.x + bb.size.width) * Double(w)
            let y1 = Double(1.0 - (bb.origin.y + bb.size.height)) * Double(h)
            let y2 = Double(1.0 - bb.origin.y) * Double(h)
            let r1 = (x1 * 10).rounded() / 10
            let r2 = (y1 * 10).rounded() / 10
            let r3 = (x2 * 10).rounded() / 10
            let r4 = (y2 * 10).rounded() / 10
            let conf = (Double(top.confidence) * 1000).rounded() / 1000
            recognized.append(OCRLine(text: txt, confidence: conf, box: [r1, r2, r3, r4]))
        }
    }
    req.recognitionLevel = .accurate
    req.recognitionLanguages = langs
    req.usesLanguageCorrection = true
    if !customWords.isEmpty {
        req.customWords = customWords
    }

    let handler = VNImageRequestHandler(cgImage: cgImg, options: [:])
    try? handler.perform([req])

    recognized.sort { a, b in
        let ay = 0.5 * (a.box[1] + a.box[3])
        let by = 0.5 * (b.box[1] + b.box[3])
        let ah = max(8.0, a.box[3] - a.box[1])
        if abs(ay - by) > 0.45 * ah {
            return ay < by
        }
        return a.box[0] < b.box[0]
    }
    return OCRResult(file: path, w: w, h: h, lines: recognized)
}

var args = Array(CommandLine.arguments.dropFirst())
if args.isEmpty || args.contains("-h") || args.contains("--help") {
    printUsage()
    exit(args.isEmpty ? 1 : 0)
}

var langs = ["ko-KR", "en-US"]
var listPath: String?
var outPath: String?
var singleImage: String?
var customWords: [String] = []
var positional: [String] = []

var idx = 0
while idx < args.count {
    let a = args[idx]
    switch a {
    case "--langs", "-l":
        idx += 1
        if idx < args.count {
            langs = args[idx].split(separator: ",").map { String($0).trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty }
        }
    case "--list":
        idx += 1
        if idx < args.count { listPath = args[idx] }
    case "--out", "-o":
        idx += 1
        if idx < args.count { outPath = args[idx] }
    case "--image", "-i":
        idx += 1
        if idx < args.count { singleImage = args[idx] }
    case "--words":
        idx += 1
        if idx < args.count {
            customWords = args[idx].split(separator: ",").map { String($0).trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty }
        }
    default:
        positional.append(a)
    }
    idx += 1
}

if listPath == nil && singleImage == nil && positional.count >= 2 {
    listPath = positional[0]
    outPath = positional[1]
    if positional.count >= 3 {
        langs = positional[2].split(separator: ",").map { String($0) }
    }
}

let encoder = JSONEncoder()

if let img = singleImage {
    let res = recognizeImage(path: img, langs: langs, customWords: customWords)
    if let data = try? encoder.encode(res), let line = String(data: data, encoding: .utf8) {
        print(line)
    }
    exit(0)
}

guard let lp = listPath, let op = outPath else {
    printUsage()
    exit(1)
}

guard let content = try? String(contentsOfFile: lp, encoding: .utf8) else {
    FileHandle.standardError.write(Data("Failed to read list file: \(lp)\n".utf8))
    exit(2)
}

let files = content
    .components(separatedBy: .newlines)
    .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
    .filter { !$0.isEmpty }

if files.isEmpty {
    try? "".write(toFile: op, atomically: true, encoding: .utf8)
    exit(0)
}

var results = Array<String>(repeating: "", count: files.count)
let lock = NSLock()

DispatchQueue.concurrentPerform(iterations: files.count) { i in
    autoreleasepool {
        let res = recognizeImage(path: files[i], langs: langs, customWords: customWords)
        let localEnc = JSONEncoder()
        if let data = try? localEnc.encode(res), let str = String(data: data, encoding: .utf8) {
            lock.lock()
            results[i] = str
            lock.unlock()
        }
    }
}

let joined = results.filter { !$0.isEmpty }.joined(separator: "\n") + "\n"
do {
    try joined.write(toFile: op, atomically: true, encoding: .utf8)
} catch {
    FileHandle.standardError.write(Data("Failed to write output: \(op)\n".utf8))
    exit(3)
}

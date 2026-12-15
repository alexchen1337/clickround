import AppKit
import ClickroundCore
import Foundation
import QuartzCore

public struct SafetyCountdownState: Sendable, Equatable {
    public let label: String
    public let remainingS: Double
    public let totalS: Double

    public init(label: String, remainingS: Double, totalS: Double) {
        self.label = label
        self.remainingS = remainingS
        self.totalS = totalS
    }

    public func toJSONObject() -> [String: JSONValue] {
        [
            "label": .string(label),
            "remaining_s": .double(remainingS),
            "total_s": .double(totalS),
        ]
    }
}

public struct OverlayAnnotation: Sendable, Equatable {
    public let bbox: [Double]
    public let text: String

    public init(bbox: [Double], text: String) {
        self.bbox = bbox
        self.text = text
    }

    public func toJSONObject() -> [String: JSONValue] {
        [
            "bbox": .array(bbox.map { .double($0) }),
            "text": .string(text),
        ]
    }
}

public struct OverlayState: Sendable, Equatable {
    public let active: Bool
    public let status: String
    public let transcript: String
    public let targetBbox: [Double]?
    public let clickPoint: [Double]?
    public let latencyMs: Double?
    public let safetyCountdown: SafetyCountdownState?
    public let annotations: [OverlayAnnotation]

    public init(
        active: Bool = false,
        status: String = "",
        transcript: String = "",
        targetBbox: [Double]? = nil,
        clickPoint: [Double]? = nil,
        latencyMs: Double? = nil,
        safetyCountdown: SafetyCountdownState? = nil,
        annotations: [OverlayAnnotation] = []
    ) {
        self.active = active
        self.status = status
        self.transcript = transcript
        self.targetBbox = targetBbox
        self.clickPoint = clickPoint
        self.latencyMs = latencyMs
        self.safetyCountdown = safetyCountdown
        self.annotations = annotations
    }

    public func toJSONObject() -> [String: JSONValue] {
        [
            "active": .bool(active),
            "status": .string(status),
            "transcript": .string(transcript),
            "target_bbox": targetBbox.map { .array($0.map { .double($0) }) } ?? .null,
            "click_point": clickPoint.map { .array($0.map { .double($0) }) } ?? .null,
            "latency_ms": latencyMs.map { .double($0) } ?? .null,
            "safety_countdown": safetyCountdown.map { .object($0.toJSONObject()) } ?? .null,
            "annotations": .array(annotations.map { .object($0.toJSONObject()) }),
        ]
    }
}

private final class FlippedOverlayView: NSView {
    override var isFlipped: Bool { true }
}

public final class OverlayHUD: @unchecked Sendable {
    private var window: NSWindow?
    private var rootLayer: CALayer?

    private let borderLayer = CAShapeLayer()
    private let targetBboxLayer = CAShapeLayer()
    private let rippleLayer = CAShapeLayer()
    private let clickDotLayer = CAShapeLayer()
    private let latencyPillLayer = CALayer()
    private let latencyTextLayer = CATextLayer()

    private let statusPillLayer = CALayer()
    private let statusTextLayer = CATextLayer()
    private let transcriptTextLayer = CATextLayer()

    private let safetyPillLayer = CALayer()
    private let safetyLabelLayer = CATextLayer()
    private let safetyTrackLayer = CALayer()
    private let safetyFillLayer = CALayer()

    private var annotationLayers: [CALayer] = []
    private var scaleFactor: CGFloat = 2.0

    public init() {
        if Thread.isMainThread {
            MainActor.assumeIsolated {
                self.setupWindowOnMain()
            }
        } else {
            DispatchQueue.main.sync {
                MainActor.assumeIsolated {
                    self.setupWindowOnMain()
                }
            }
        }
    }

    public func update(_ state: OverlayState) {
        if Thread.isMainThread {
            MainActor.assumeIsolated {
                self.applyOnMain(state)
            }
        } else {
            DispatchQueue.main.async {
                MainActor.assumeIsolated {
                    self.applyOnMain(state)
                }
            }
        }
    }

    public func hide() {
        update(OverlayState())
    }

    @MainActor
    private func setupWindowOnMain() {
        let screenFrame = NSScreen.screens.first?.frame
            ?? NSScreen.main?.frame
            ?? NSRect(x: 0, y: 0, width: 1280, height: 800)

        let win = NSWindow(
            contentRect: screenFrame,
            styleMask: [.borderless],
            backing: .buffered,
            defer: false
        )
        win.ignoresMouseEvents = true
        win.sharingType = .none
        win.level = .screenSaver
        win.isOpaque = false
        win.backgroundColor = .clear
        win.hasShadow = false
        win.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary, .ignoresCycle]

        scaleFactor = max(1.0, win.backingScaleFactor)

        let view = FlippedOverlayView(frame: NSRect(origin: .zero, size: screenFrame.size))
        let root = CALayer()
        root.frame = CGRect(origin: .zero, size: screenFrame.size)
        root.isGeometryFlipped = true
        root.contentsScale = scaleFactor
        view.layer = root
        view.wantsLayer = true
        win.contentView = view

        configureLayers(root: root)

        self.window = win
        self.rootLayer = root
    }

    @MainActor
    private func configureLayers(root: CALayer) {
        borderLayer.fillColor = NSColor.clear.cgColor
        borderLayer.strokeColor = NSColor(calibratedRed: 0.22, green: 0.82, blue: 0.96, alpha: 0.55).cgColor
        borderLayer.lineWidth = 4.0
        borderLayer.shadowColor = NSColor(calibratedRed: 0.22, green: 0.82, blue: 0.96, alpha: 0.75).cgColor
        borderLayer.shadowRadius = 10.0
        borderLayer.shadowOpacity = 0.8
        borderLayer.shadowOffset = .zero
        borderLayer.isHidden = true
        borderLayer.contentsScale = scaleFactor
        root.addSublayer(borderLayer)

        targetBboxLayer.fillColor = NSColor(calibratedRed: 0.20, green: 0.78, blue: 0.98, alpha: 0.14).cgColor
        targetBboxLayer.strokeColor = NSColor(calibratedRed: 0.25, green: 0.88, blue: 1.0, alpha: 0.92).cgColor
        targetBboxLayer.lineWidth = 2.0
        targetBboxLayer.shadowColor = NSColor(calibratedRed: 0.25, green: 0.88, blue: 1.0, alpha: 0.8).cgColor
        targetBboxLayer.shadowRadius = 8.0
        targetBboxLayer.shadowOpacity = 0.7
        targetBboxLayer.shadowOffset = .zero
        targetBboxLayer.isHidden = true
        targetBboxLayer.contentsScale = scaleFactor
        root.addSublayer(targetBboxLayer)

        rippleLayer.fillColor = NSColor.clear.cgColor
        rippleLayer.strokeColor = NSColor(calibratedRed: 0.25, green: 0.95, blue: 0.82, alpha: 0.95).cgColor
        rippleLayer.lineWidth = 2.5
        rippleLayer.isHidden = true
        rippleLayer.contentsScale = scaleFactor
        root.addSublayer(rippleLayer)

        clickDotLayer.fillColor = NSColor(calibratedRed: 0.25, green: 0.95, blue: 0.82, alpha: 0.95).cgColor
        clickDotLayer.strokeColor = NSColor.white.cgColor
        clickDotLayer.lineWidth = 1.5
        clickDotLayer.isHidden = true
        clickDotLayer.contentsScale = scaleFactor
        root.addSublayer(clickDotLayer)

        latencyPillLayer.backgroundColor = NSColor(calibratedWhite: 0.08, alpha: 0.86).cgColor
        latencyPillLayer.borderColor = NSColor(calibratedRed: 0.25, green: 0.95, blue: 0.82, alpha: 0.75).cgColor
        latencyPillLayer.borderWidth = 1.0
        latencyPillLayer.cornerRadius = 8.0
        latencyPillLayer.isHidden = true
        latencyPillLayer.contentsScale = scaleFactor

        latencyTextLayer.font = NSFont.monospacedDigitSystemFont(ofSize: 11, weight: .semibold)
        latencyTextLayer.fontSize = 11
        latencyTextLayer.foregroundColor = NSColor(calibratedRed: 0.55, green: 0.98, blue: 0.88, alpha: 1.0).cgColor
        latencyTextLayer.alignmentMode = .center
        latencyTextLayer.contentsScale = scaleFactor
        latencyPillLayer.addSublayer(latencyTextLayer)
        root.addSublayer(latencyPillLayer)

        statusPillLayer.backgroundColor = NSColor(calibratedWhite: 0.07, alpha: 0.82).cgColor
        statusPillLayer.borderColor = NSColor(calibratedWhite: 1.0, alpha: 0.18).cgColor
        statusPillLayer.borderWidth = 1.0
        statusPillLayer.cornerRadius = 16.0
        statusPillLayer.shadowColor = NSColor.black.cgColor
        statusPillLayer.shadowRadius = 14.0
        statusPillLayer.shadowOpacity = 0.45
        statusPillLayer.shadowOffset = CGSize(width: 0, height: 4)
        statusPillLayer.isHidden = true
        statusPillLayer.contentsScale = scaleFactor

        statusTextLayer.font = NSFont.systemFont(ofSize: 12, weight: .semibold)
        statusTextLayer.fontSize = 12
        statusTextLayer.foregroundColor = NSColor(calibratedRed: 0.40, green: 0.92, blue: 1.0, alpha: 1.0).cgColor
        statusTextLayer.alignmentMode = .center
        statusTextLayer.truncationMode = .end
        statusTextLayer.contentsScale = scaleFactor
        statusPillLayer.addSublayer(statusTextLayer)

        transcriptTextLayer.font = NSFont.systemFont(ofSize: 13, weight: .regular)
        transcriptTextLayer.fontSize = 13
        transcriptTextLayer.foregroundColor = NSColor(calibratedWhite: 0.96, alpha: 0.95).cgColor
        transcriptTextLayer.alignmentMode = .center
        transcriptTextLayer.truncationMode = .end
        transcriptTextLayer.contentsScale = scaleFactor
        statusPillLayer.addSublayer(transcriptTextLayer)
        root.addSublayer(statusPillLayer)

        safetyPillLayer.backgroundColor = NSColor(calibratedRed: 0.18, green: 0.06, blue: 0.06, alpha: 0.90).cgColor
        safetyPillLayer.borderColor = NSColor(calibratedRed: 1.0, green: 0.35, blue: 0.32, alpha: 0.88).cgColor
        safetyPillLayer.borderWidth = 1.5
        safetyPillLayer.cornerRadius = 12.0
        safetyPillLayer.isHidden = true
        safetyPillLayer.contentsScale = scaleFactor

        safetyLabelLayer.font = NSFont.systemFont(ofSize: 12, weight: .semibold)
        safetyLabelLayer.fontSize = 12
        safetyLabelLayer.foregroundColor = NSColor(calibratedRed: 1.0, green: 0.84, blue: 0.82, alpha: 1.0).cgColor
        safetyLabelLayer.alignmentMode = .center
        safetyLabelLayer.truncationMode = .end
        safetyLabelLayer.contentsScale = scaleFactor
        safetyPillLayer.addSublayer(safetyLabelLayer)

        safetyTrackLayer.backgroundColor = NSColor(calibratedWhite: 1.0, alpha: 0.15).cgColor
        safetyTrackLayer.cornerRadius = 3.0
        safetyPillLayer.addSublayer(safetyTrackLayer)

        safetyFillLayer.backgroundColor = NSColor(calibratedRed: 1.0, green: 0.36, blue: 0.32, alpha: 0.95).cgColor
        safetyFillLayer.cornerRadius = 3.0
        safetyTrackLayer.addSublayer(safetyFillLayer)
        root.addSublayer(safetyPillLayer)
    }

    @MainActor
    private func applyOnMain(_ state: OverlayState) {
        guard let win = window, let root = rootLayer else { return }

        if let screenFrame = NSScreen.screens.first?.frame {
            if win.frame != screenFrame {
                win.setFrame(screenFrame, display: false)
                root.frame = CGRect(origin: .zero, size: screenFrame.size)
            }
            scaleFactor = max(1.0, win.backingScaleFactor)
        }

        let bounds = root.bounds
        let hasVisuals = state.active
            || !state.status.isEmpty
            || !state.transcript.isEmpty
            || state.targetBbox != nil
            || state.clickPoint != nil
            || state.safetyCountdown != nil
            || !state.annotations.isEmpty

        if !hasVisuals {
            clearVisualLayers()
            win.orderOut(nil)
            return
        }

        CATransaction.begin()
        CATransaction.setDisableActions(true)

        if state.active {
            borderLayer.isHidden = false
            borderLayer.frame = bounds
            let insetRect = bounds.insetBy(dx: 2.0, dy: 2.0)
            borderLayer.path = CGPath(roundedRect: insetRect, cornerWidth: 10.0, cornerHeight: 10.0, transform: nil)
        } else {
            borderLayer.isHidden = true
        }

        if let bbox = state.targetBbox, bbox.count == 4 {
            let rect = normalizedRect(bbox, in: bounds)
            targetBboxLayer.isHidden = false
            targetBboxLayer.frame = bounds
            targetBboxLayer.path = CGPath(roundedRect: rect, cornerWidth: 6.0, cornerHeight: 6.0, transform: nil)
        } else {
            targetBboxLayer.isHidden = true
        }

        if let cp = state.clickPoint, cp.count >= 2 {
            let pt = CGPoint(x: cp[0] * bounds.width, y: cp[1] * bounds.height)
            let dotSize: CGFloat = 10.0
            clickDotLayer.isHidden = false
            clickDotLayer.frame = CGRect(
                x: pt.x - dotSize * 0.5,
                y: pt.y - dotSize * 0.5,
                width: dotSize,
                height: dotSize
            )
            clickDotLayer.path = CGPath(
                ellipseIn: CGRect(origin: .zero, size: CGSize(width: dotSize, height: dotSize)),
                transform: nil
            )

            let rippleBase: CGFloat = 24.0
            rippleLayer.isHidden = false
            rippleLayer.frame = CGRect(
                x: pt.x - rippleBase * 0.5,
                y: pt.y - rippleBase * 0.5,
                width: rippleBase,
                height: rippleBase
            )
            rippleLayer.path = CGPath(
                ellipseIn: CGRect(origin: .zero, size: CGSize(width: rippleBase, height: rippleBase)),
                transform: nil
            )

            if let ms = state.latencyMs {
                let text = "\(Int(ms.rounded()))ms"
                let pillW: CGFloat = max(44.0, CGFloat(text.count) * 8.0 + 14.0)
                let pillH: CGFloat = 20.0
                let pillX = min(bounds.width - pillW - 8.0, pt.x + 14.0)
                let pillY = max(8.0, pt.y - 10.0)
                latencyPillLayer.isHidden = false
                latencyPillLayer.frame = CGRect(x: pillX, y: pillY, width: pillW, height: pillH)
                latencyTextLayer.string = text
                latencyTextLayer.frame = CGRect(x: 0, y: 3, width: pillW, height: pillH - 4)
            } else {
                latencyPillLayer.isHidden = true
            }
        } else {
            clickDotLayer.isHidden = true
            rippleLayer.isHidden = true
            rippleLayer.removeAllAnimations()
            latencyPillLayer.isHidden = true
        }

        let showPill = !state.status.isEmpty || !state.transcript.isEmpty
        if showPill {
            let pillW = min(560.0, max(240.0, bounds.width * 0.42))
            let hasTranscript = !state.transcript.isEmpty
            let pillH: CGFloat = hasTranscript ? 52.0 : 32.0
            let pillX = (bounds.width - pillW) * 0.5
            let pillY: CGFloat = 18.0
            statusPillLayer.isHidden = false
            statusPillLayer.frame = CGRect(x: pillX, y: pillY, width: pillW, height: pillH)
            statusTextLayer.string = state.status.isEmpty ? "Clickround" : state.status
            statusTextLayer.frame = CGRect(x: 14.0, y: 7.0, width: pillW - 28.0, height: 18.0)

            if hasTranscript {
                transcriptTextLayer.isHidden = false
                transcriptTextLayer.string = state.transcript
                transcriptTextLayer.frame = CGRect(x: 14.0, y: 26.0, width: pillW - 28.0, height: 20.0)
            } else {
                transcriptTextLayer.isHidden = true
            }
        } else {
            statusPillLayer.isHidden = true
        }

        if let safety = state.safetyCountdown {
            let pillW: CGFloat = 340.0
            let pillH: CGFloat = 46.0
            let pillX = (bounds.width - pillW) * 0.5
            let pillY: CGFloat = showPill ? 80.0 : 18.0
            safetyPillLayer.isHidden = false
            safetyPillLayer.frame = CGRect(x: pillX, y: pillY, width: pillW, height: pillH)
            safetyLabelLayer.string = String(
                format: "Confirm: %@ (%.1fs)",
                safety.label,
                max(0.0, safety.remainingS)
            )
            safetyLabelLayer.frame = CGRect(x: 12.0, y: 7.0, width: pillW - 24.0, height: 18.0)

            let trackFrame = CGRect(x: 14.0, y: 31.0, width: pillW - 28.0, height: 6.0)
            safetyTrackLayer.frame = trackFrame
            let ratio = safety.totalS > 0 ? min(1.0, max(0.0, safety.remainingS / safety.totalS)) : 0.0
            safetyFillLayer.frame = CGRect(
                x: 0,
                y: 0,
                width: trackFrame.width * CGFloat(ratio),
                height: trackFrame.height
            )
        } else {
            safetyPillLayer.isHidden = true
        }

        for layer in annotationLayers {
            layer.removeFromSuperlayer()
        }
        annotationLayers.removeAll(keepingCapacity: true)

        for annotation in state.annotations where annotation.bbox.count == 4 {
            let rect = normalizedRect(annotation.bbox, in: bounds)
            let box = CAShapeLayer()
            box.frame = bounds
            box.fillColor = NSColor(calibratedRed: 0.98, green: 0.72, blue: 0.18, alpha: 0.12).cgColor
            box.strokeColor = NSColor(calibratedRed: 1.0, green: 0.78, blue: 0.24, alpha: 0.95).cgColor
            box.lineWidth = 2.0
            box.lineDashPattern = [6, 3]
            box.path = CGPath(roundedRect: rect, cornerWidth: 5.0, cornerHeight: 5.0, transform: nil)
            box.contentsScale = scaleFactor
            root.addSublayer(box)
            annotationLayers.append(box)

            if !annotation.text.isEmpty {
                let tagW = min(280.0, max(72.0, CGFloat(annotation.text.count) * 7.2 + 16.0))
                let tagH: CGFloat = 20.0
                let tagX = min(bounds.width - tagW - 4.0, max(4.0, rect.minX))
                let tagY = rect.minY >= tagH + 6.0 ? rect.minY - tagH - 4.0 : rect.maxY + 4.0

                let tagBg = CALayer()
                tagBg.frame = CGRect(x: tagX, y: tagY, width: tagW, height: tagH)
                tagBg.backgroundColor = NSColor(calibratedWhite: 0.08, alpha: 0.88).cgColor
                tagBg.borderColor = NSColor(calibratedRed: 1.0, green: 0.78, blue: 0.24, alpha: 0.85).cgColor
                tagBg.borderWidth = 1.0
                tagBg.cornerRadius = 6.0
                tagBg.contentsScale = scaleFactor

                let txt = CATextLayer()
                txt.frame = CGRect(x: 6.0, y: 2.0, width: tagW - 12.0, height: tagH - 4.0)
                txt.string = annotation.text
                txt.font = NSFont.systemFont(ofSize: 11, weight: .medium)
                txt.fontSize = 11
                txt.foregroundColor = NSColor(calibratedRed: 1.0, green: 0.92, blue: 0.65, alpha: 1.0).cgColor
                txt.truncationMode = .end
                txt.contentsScale = scaleFactor
                tagBg.addSublayer(txt)

                root.addSublayer(tagBg)
                annotationLayers.append(tagBg)
            }
        }

        CATransaction.commit()

        if state.clickPoint != nil {
            triggerRippleAnimation()
        }

        win.orderFrontRegardless()
    }

    @MainActor
    private func triggerRippleAnimation() {
        rippleLayer.removeAllAnimations()

        let scaleAnim = CABasicAnimation(keyPath: "transform.scale")
        scaleAnim.fromValue = 0.45
        scaleAnim.toValue = 2.2
        scaleAnim.duration = 0.42
        scaleAnim.timingFunction = CAMediaTimingFunction(name: .easeOut)

        let fadeAnim = CABasicAnimation(keyPath: "opacity")
        fadeAnim.fromValue = 0.95
        fadeAnim.toValue = 0.0
        fadeAnim.duration = 0.42
        fadeAnim.timingFunction = CAMediaTimingFunction(name: .easeOut)

        let group = CAAnimationGroup()
        group.animations = [scaleAnim, fadeAnim]
        group.duration = 0.42
        group.fillMode = .forwards
        group.isRemovedOnCompletion = false
        rippleLayer.add(group, forKey: "clickRipple")
    }

    @MainActor
    private func clearVisualLayers() {
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        borderLayer.isHidden = true
        targetBboxLayer.isHidden = true
        rippleLayer.isHidden = true
        rippleLayer.removeAllAnimations()
        clickDotLayer.isHidden = true
        latencyPillLayer.isHidden = true
        statusPillLayer.isHidden = true
        safetyPillLayer.isHidden = true
        for layer in annotationLayers {
            layer.removeFromSuperlayer()
        }
        annotationLayers.removeAll(keepingCapacity: true)
        CATransaction.commit()
    }

    private func normalizedRect(_ bbox: [Double], in bounds: CGRect) -> CGRect {
        let x0 = min(1.0, max(0.0, bbox[0])) * bounds.width
        let y0 = min(1.0, max(0.0, bbox[1])) * bounds.height
        let x1 = min(1.0, max(0.0, bbox[2])) * bounds.width
        let y1 = min(1.0, max(0.0, bbox[3])) * bounds.height
        return CGRect(
            x: min(x0, x1),
            y: min(y0, y1),
            width: max(2.0, abs(x1 - x0)),
            height: max(2.0, abs(y1 - y0))
        )
    }
}

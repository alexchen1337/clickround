import Foundation

public struct Point2D: Sendable, Equatable, Codable {
    public var x: Double
    public var y: Double

    public init(x: Double, y: Double) {
        self.x = x
        self.y = y
    }
}

public enum MouseSpeed: String, Sendable, Equatable, Codable, CaseIterable {
    case instant
    case fast
    case natural
}

public func generateTrajectory(
    from start: Point2D,
    to end: Point2D,
    speed: MouseSpeed
) -> [(point: Point2D, delayUs: UInt32)] {
    let dx = end.x - start.x
    let dy = end.y - start.y
    let distance = hypot(dx, dy)

    if speed == .instant || distance < 1.0 {
        return [(point: end, delayUs: 0)]
    }

    let steps: Int
    let totalDurationUs: Double
    let arcScale: Double

    switch speed {
    case .instant:
        return [(point: end, delayUs: 0)]
    case .fast:
        steps = min(18, max(6, Int(distance / 80.0) + 6))
        totalDurationUs = min(90_000.0, max(32_000.0, 28_000.0 + distance * 42.0))
        arcScale = min(10.0, distance * 0.03)
    case .natural:
        steps = min(42, max(14, Int(distance / 35.0) + 12))
        totalDurationUs = min(260_000.0, max(110_000.0, 90_000.0 + distance * 120.0))
        arcScale = min(28.0, distance * 0.08)
    }

    let nx = -dy / distance
    let ny = dx / distance

    let cp1 = Point2D(
        x: start.x + dx * 0.32 + nx * arcScale,
        y: start.y + dy * 0.32 + ny * arcScale
    )
    let cp2 = Point2D(
        x: start.x + dx * 0.68 + nx * (arcScale * 0.45),
        y: start.y + dy * 0.68 + ny * (arcScale * 0.45)
    )

    let stepDelayUs = UInt32(max(500.0, (totalDurationUs / Double(steps)).rounded()))
    var result: [(point: Point2D, delayUs: UInt32)] = []
    result.reserveCapacity(steps + 1)
    result.append((point: start, delayUs: 0))

    for i in 1...steps {
        if i == steps {
            result.append((point: end, delayUs: stepDelayUs))
            break
        }
        let tau = Double(i) / Double(steps)
        let tau3 = tau * tau * tau
        let tau4 = tau3 * tau
        let tau5 = tau4 * tau
        let u = 10.0 * tau3 - 15.0 * tau4 + 6.0 * tau5

        let omt = 1.0 - u
        let omt2 = omt * omt
        let omt3 = omt2 * omt
        let u2 = u * u
        let u3 = u2 * u

        let px = omt3 * start.x
            + 3.0 * omt2 * u * cp1.x
            + 3.0 * omt * u2 * cp2.x
            + u3 * end.x
        let py = omt3 * start.y
            + 3.0 * omt2 * u * cp1.y
            + 3.0 * omt * u2 * cp2.y
            + u3 * end.y

        result.append((point: Point2D(x: px, y: py), delayUs: stepDelayUs))
    }

    return result
}

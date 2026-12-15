import ClickroundCore
import CoreGraphics
import Foundation

public let CLICKROUND_EVENT_MAGIC: Int64 = 0x434C_4B52_5359_4E54

public enum MouseButton: String, Sendable {
    case left
    case right
    case middle
}

public enum InputError: Error, Sendable {
    case humanOverrideActive
    case humanInterrupted
    case invalidKey(String)
    case eventCreationFailed
}

public final class InputController: @unchecked Sendable {
    public typealias HumanYieldChecker = @Sendable () -> Bool

    private let humanYieldChecker: HumanYieldChecker

    public init(humanYieldChecker: @escaping HumanYieldChecker = { false }) {
        self.humanYieldChecker = humanYieldChecker
    }

    public static func resolveScreenPoint(x: Double, y: Double, normalized: Bool) -> CGPoint {
        guard normalized else {
            return CGPoint(x: x, y: y)
        }
        let bounds = CGDisplayBounds(CGMainDisplayID())
        let resolvedX = bounds.origin.x + x * bounds.size.width
        let resolvedY = bounds.origin.y + y * bounds.size.height
        return CGPoint(x: resolvedX, y: resolvedY)
    }

    public func move(to point: CGPoint, speed: MouseSpeed = .fast) throws {
        try checkNotOverridden()
        let start = currentCursorPosition() ?? point
        try executeMoveTrajectory(from: start, to: point, speed: speed, dragButton: nil)
    }

    public func click(
        at point: CGPoint,
        button: MouseButton = .left,
        clicks: Int = 1,
        speed: MouseSpeed = .fast
    ) throws {
        try checkNotOverridden()
        let start = currentCursorPosition() ?? point
        try executeMoveTrajectory(from: start, to: point, speed: speed, dragButton: nil)

        guard let source = makeSource() else {
            throw InputError.eventCreationFailed
        }

        let (downType, upType, cgButton) = mouseTypes(for: button)
        let clickCount = max(1, clicks)

        for state in 1...clickCount {
            if humanYieldChecker() {
                throw InputError.humanInterrupted
            }
            guard let down = CGEvent(
                mouseEventSource: source,
                mouseType: downType,
                mouseCursorPosition: point,
                mouseButton: cgButton
            ),
            let up = CGEvent(
                mouseEventSource: source,
                mouseType: upType,
                mouseCursorPosition: point,
                mouseButton: cgButton
            ) else {
                throw InputError.eventCreationFailed
            }

            down.setIntegerValueField(.mouseEventClickState, value: Int64(state))
            tagEvent(down)
            down.post(tap: .cghidEventTap)

            usleep(8_000)

            up.setIntegerValueField(.mouseEventClickState, value: Int64(state))
            tagEvent(up)
            up.post(tap: .cghidEventTap)

            if state < clickCount {
                usleep(20_000)
            }
        }
    }

    public func drag(
        from start: CGPoint,
        to end: CGPoint,
        button: MouseButton = .left,
        speed: MouseSpeed = .natural
    ) throws {
        try checkNotOverridden()
        let current = currentCursorPosition() ?? start
        try executeMoveTrajectory(from: current, to: start, speed: .fast, dragButton: nil)

        guard let source = makeSource() else {
            throw InputError.eventCreationFailed
        }
        let (downType, upType, cgButton) = mouseTypes(for: button)

        guard let down = CGEvent(
            mouseEventSource: source,
            mouseType: downType,
            mouseCursorPosition: start,
            mouseButton: cgButton
        ) else {
            throw InputError.eventCreationFailed
        }
        tagEvent(down)
        down.post(tap: .cghidEventTap)

        usleep(12_000)

        var lastPoint = start
        do {
            lastPoint = try executeMoveTrajectory(
                from: start,
                to: end,
                speed: speed,
                dragButton: button
            )
        } catch {
            postMouseUp(source: source, upType: upType, button: cgButton, at: lastPoint)
            throw error
        }

        usleep(8_000)
        postMouseUp(source: source, upType: upType, button: cgButton, at: end)
    }

    public func scroll(at point: CGPoint?, deltaX: Double, deltaY: Double) throws {
        try checkNotOverridden()
        if let point {
            let current = currentCursorPosition() ?? point
            if hypot(point.x - current.x, point.y - current.y) >= 1.0 {
                try executeMoveTrajectory(from: current, to: point, speed: .fast, dragButton: nil)
            }
        }

        if humanYieldChecker() {
            throw InputError.humanInterrupted
        }
        guard let source = makeSource() else {
            throw InputError.eventCreationFailed
        }

        guard let ev = CGEvent(
            scrollWheelEvent2Source: source,
            units: .pixel,
            wheelCount: 2,
            wheel1: Int32(deltaY.rounded()),
            wheel2: Int32(deltaX.rounded()),
            wheel3: 0
        ) else {
            throw InputError.eventCreationFailed
        }
        tagEvent(ev)
        ev.post(tap: .cghidEventTap)
    }

    public func typeText(_ text: String, delayMs: Double = 0.0) throws {
        try checkNotOverridden()
        guard let source = makeSource() else {
            throw InputError.eventCreationFailed
        }

        let normalizedText = text.replacingOccurrences(of: "\r\n", with: "\n")
        let delayUs = delayMs > 0 ? useconds_t((delayMs * 1000.0).rounded()) : 0

        var pendingSegment = ""

        func flushSegment() throws {
            guard !pendingSegment.isEmpty else { return }
            let codeUnits = Array(pendingSegment.utf16)
            pendingSegment.removeAll(keepingCapacity: true)

            var idx = 0
            while idx < codeUnits.count {
                if humanYieldChecker() {
                    throw InputError.humanInterrupted
                }
                var end = min(idx + 20, codeUnits.count)
                if end < codeUnits.count {
                    let last = codeUnits[end - 1]
                    if last >= 0xD800 && last <= 0xDBFF && end - idx > 1 {
                        end -= 1
                    }
                }
                let chunk = Array(codeUnits[idx..<end])
                try postUnicodeChunk(chunk, source: source)
                idx = end
                if delayUs > 0 {
                    usleep(delayUs)
                }
            }
        }

        for ch in normalizedText {
            if humanYieldChecker() {
                throw InputError.humanInterrupted
            }
            if ch == "\n" {
                try flushSegment()
                try postVirtualKey(0x24, flags: CGEventFlags(rawValue: 0), source: source)
                if delayUs > 0 { usleep(delayUs) }
            } else if ch == "\t" {
                try flushSegment()
                try postVirtualKey(0x30, flags: CGEventFlags(rawValue: 0), source: source)
                if delayUs > 0 { usleep(delayUs) }
            } else {
                pendingSegment.append(ch)
            }
        }
        try flushSegment()
    }

    public func keyCombo(_ keys: [String]) throws {
        try checkNotOverridden()
        guard let source = makeSource() else {
            throw InputError.eventCreationFailed
        }

        var flags = CGEventFlags(rawValue: 0)
        var primaryKeyCodes: [CGKeyCode] = []

        for raw in keys {
            let token = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            guard !token.isEmpty else { continue }

            switch token {
            case "cmd", "command", "super", "meta":
                flags.insert(.maskCommand)
            case "ctrl", "control":
                flags.insert(.maskControl)
            case "opt", "option", "alt":
                flags.insert(.maskAlternate)
            case "shift":
                flags.insert(.maskShift)
            case "fn":
                flags.insert(.maskSecondaryFn)
            default:
                guard let keyCode = Self.keyCodeMap[token] else {
                    throw InputError.invalidKey(raw)
                }
                primaryKeyCodes.append(keyCode)
            }
        }

        defer {
            postClearFlagsTrail(source: source)
        }

        if primaryKeyCodes.isEmpty {
            if let flagsDown = CGEvent(keyboardEventSource: source, virtualKey: 0, keyDown: true) {
                flagsDown.type = .flagsChanged
                tagEvent(flagsDown, flags: flags)
                flagsDown.post(tap: .cghidEventTap)
            }
            usleep(12_000)
            return
        }

        for keyCode in primaryKeyCodes {
            if humanYieldChecker() {
                throw InputError.humanInterrupted
            }
            try postVirtualKey(keyCode, flags: flags, source: source)
        }
    }

    private func checkNotOverridden() throws {
        if humanYieldChecker() {
            throw InputError.humanOverrideActive
        }
    }

    private func makeSource() -> CGEventSource? {
        CGEventSource(stateID: .hidSystemState)
    }

    private func currentCursorPosition() -> CGPoint? {
        CGEvent(source: nil)?.location
    }

    private func tagEvent(_ event: CGEvent, flags: CGEventFlags = CGEventFlags(rawValue: 0)) {
        event.setIntegerValueField(.eventSourceUserData, value: CLICKROUND_EVENT_MAGIC)
        event.flags = flags
    }

    private func mouseTypes(for button: MouseButton) -> (CGEventType, CGEventType, CGMouseButton) {
        switch button {
        case .left:
            return (.leftMouseDown, .leftMouseUp, .left)
        case .right:
            return (.rightMouseDown, .rightMouseUp, .right)
        case .middle:
            return (.otherMouseDown, .otherMouseUp, .center)
        }
    }

    private func dragType(for button: MouseButton) -> (CGEventType, CGMouseButton) {
        switch button {
        case .left:
            return (.leftMouseDragged, .left)
        case .right:
            return (.rightMouseDragged, .right)
        case .middle:
            return (.otherMouseDragged, .center)
        }
    }

    @discardableResult
    private func executeMoveTrajectory(
        from start: CGPoint,
        to end: CGPoint,
        speed: MouseSpeed,
        dragButton: MouseButton?
    ) throws -> CGPoint {
        guard let source = makeSource() else {
            throw InputError.eventCreationFailed
        }

        let steps = generateTrajectory(
            from: Point2D(x: start.x, y: start.y),
            to: Point2D(x: end.x, y: end.y),
            speed: speed
        )

        var lastPoint = start
        for step in steps {
            if step.delayUs > 0 {
                try sleepInterruptible(microseconds: step.delayUs)
            }
            if humanYieldChecker() {
                throw InputError.humanInterrupted
            }

            let pt = CGPoint(x: step.point.x, y: step.point.y)
            let eventType: CGEventType
            let cgButton: CGMouseButton
            if let dragButton {
                (eventType, cgButton) = dragType(for: dragButton)
            } else {
                eventType = .mouseMoved
                cgButton = .left
            }

            guard let ev = CGEvent(
                mouseEventSource: source,
                mouseType: eventType,
                mouseCursorPosition: pt,
                mouseButton: cgButton
            ) else {
                throw InputError.eventCreationFailed
            }
            tagEvent(ev)
            ev.post(tap: .cghidEventTap)
            lastPoint = pt
        }
        return lastPoint
    }

    private func sleepInterruptible(microseconds: UInt32) throws {
        var remaining = microseconds
        while remaining > 0 {
            if humanYieldChecker() {
                throw InputError.humanInterrupted
            }
            let slice = min(remaining, 1_000)
            usleep(slice)
            remaining -= slice
        }
        if humanYieldChecker() {
            throw InputError.humanInterrupted
        }
    }

    private func postMouseUp(
        source: CGEventSource,
        upType: CGEventType,
        button: CGMouseButton,
        at point: CGPoint
    ) {
        if let up = CGEvent(
            mouseEventSource: source,
            mouseType: upType,
            mouseCursorPosition: point,
            mouseButton: button
        ) {
            tagEvent(up)
            up.post(tap: .cghidEventTap)
        }
    }

    private func postUnicodeChunk(_ chunk: [UniChar], source: CGEventSource) throws {
        guard let down = CGEvent(keyboardEventSource: source, virtualKey: 0, keyDown: true),
              let up = CGEvent(keyboardEventSource: source, virtualKey: 0, keyDown: false)
        else {
            throw InputError.eventCreationFailed
        }

        chunk.withUnsafeBufferPointer { buf in
            down.keyboardSetUnicodeString(stringLength: buf.count, unicodeString: buf.baseAddress)
            up.keyboardSetUnicodeString(stringLength: buf.count, unicodeString: buf.baseAddress)
        }

        tagEvent(down)
        down.post(tap: .cghidEventTap)
        usleep(2_000)
        tagEvent(up)
        up.post(tap: .cghidEventTap)
    }

    private func postVirtualKey(
        _ keyCode: CGKeyCode,
        flags: CGEventFlags,
        source: CGEventSource
    ) throws {
        guard let down = CGEvent(keyboardEventSource: source, virtualKey: keyCode, keyDown: true),
              let up = CGEvent(keyboardEventSource: source, virtualKey: keyCode, keyDown: false)
        else {
            throw InputError.eventCreationFailed
        }

        tagEvent(down, flags: flags)
        down.post(tap: .cghidEventTap)
        usleep(8_000)
        tagEvent(up, flags: flags)
        up.post(tap: .cghidEventTap)
    }

    private func postClearFlagsTrail(source: CGEventSource) {
        if let flagsReset = CGEvent(keyboardEventSource: source, virtualKey: 0, keyDown: false) {
            flagsReset.type = .flagsChanged
            tagEvent(flagsReset, flags: CGEventFlags(rawValue: 0))
            flagsReset.post(tap: .cghidEventTap)
        }
        if let keyReset = CGEvent(keyboardEventSource: source, virtualKey: 0, keyDown: false) {
            tagEvent(keyReset, flags: CGEventFlags(rawValue: 0))
            keyReset.post(tap: .cghidEventTap)
        }
    }

    private static let keyCodeMap: [String: CGKeyCode] = [
        "a": 0x00,
        "s": 0x01,
        "d": 0x02,
        "f": 0x03,
        "h": 0x04,
        "g": 0x05,
        "z": 0x06,
        "x": 0x07,
        "c": 0x08,
        "v": 0x09,
        "b": 0x0B,
        "q": 0x0C,
        "w": 0x0D,
        "e": 0x0E,
        "r": 0x0F,
        "y": 0x10,
        "t": 0x11,
        "1": 0x12,
        "2": 0x13,
        "3": 0x14,
        "4": 0x15,
        "6": 0x16,
        "5": 0x17,
        "=": 0x18,
        "equal": 0x18,
        "equals": 0x18,
        "plus": 0x18,
        "9": 0x19,
        "7": 0x1A,
        "-": 0x1B,
        "minus": 0x1B,
        "8": 0x1C,
        "0": 0x1D,
        "]": 0x1E,
        "rightbracket": 0x1E,
        "o": 0x1F,
        "u": 0x20,
        "[": 0x21,
        "leftbracket": 0x21,
        "i": 0x22,
        "p": 0x23,
        "return": 0x24,
        "enter": 0x24,
        "l": 0x25,
        "j": 0x26,
        "'": 0x27,
        "quote": 0x27,
        "k": 0x28,
        ";": 0x29,
        "semicolon": 0x29,
        "\\": 0x2A,
        "backslash": 0x2A,
        ",": 0x2B,
        "comma": 0x2B,
        "/": 0x2C,
        "slash": 0x2C,
        "n": 0x2D,
        "m": 0x2E,
        ".": 0x2F,
        "period": 0x2F,
        "tab": 0x30,
        " ": 0x31,
        "space": 0x31,
        "`": 0x32,
        "grave": 0x32,
        "backtick": 0x32,
        "delete": 0x33,
        "backspace": 0x33,
        "esc": 0x35,
        "escape": 0x35,
        "capslock": 0x39,
        "f5": 0x60,
        "f6": 0x61,
        "f7": 0x62,
        "f3": 0x63,
        "f8": 0x64,
        "f9": 0x65,
        "f11": 0x67,
        "f10": 0x6D,
        "f12": 0x6F,
        "home": 0x73,
        "pageup": 0x74,
        "forwarddelete": 0x75,
        "del": 0x75,
        "f4": 0x76,
        "end": 0x77,
        "f2": 0x78,
        "pagedown": 0x79,
        "f1": 0x7A,
        "left": 0x7B,
        "right": 0x7C,
        "down": 0x7D,
        "up": 0x7E,
    ]
}

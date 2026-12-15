import AppKit
import ApplicationServices
import ClickroundCore
import CoreGraphics
import Foundation

public enum AccessibilityError: Error, Sendable {
    case notTrusted
}

public struct AXElementInfo: Sendable, Equatable {
    public let role: String
    public let title: String
    public let label: String
    public let value: String?
    public let enabled: Bool
    public let focused: Bool
    public let bbox: [Double]?
    public let appName: String
    public let pid: Int

    public func toJSONObject() -> [String: JSONValue] {
        [
            "role": .string(role),
            "title": .string(title),
            "label": .string(label),
            "value": value.map { .string($0) } ?? .null,
            "enabled": .bool(enabled),
            "focused": .bool(focused),
            "bbox": bbox.map { .array($0.map { .double($0) }) } ?? .null,
            "app_name": .string(appName),
            "pid": .int(pid),
        ]
    }
}

public struct AXSnapshotResult: Sendable, Equatable {
    public let appName: String
    public let pid: Int
    public let windowTitle: String
    public let elements: [AXElementInfo]

    public func toJSONObject() -> [String: JSONValue] {
        [
            "app_name": .string(appName),
            "pid": .int(pid),
            "window_title": .string(windowTitle),
            "elements": .array(elements.map { .object($0.toJSONObject()) }),
        ]
    }
}

public final class AccessibilityBridge: @unchecked Sendable {
    private let lock = NSLock()
    private var cachedAppNames: [pid_t: String] = [:]

    public init() {}

    public static func isTrusted() -> Bool {
        AXIsProcessTrusted()
    }

    public func hitTest(x: Double, y: Double) throws -> AXElementInfo {
        guard Self.isTrusted() else {
            throw AccessibilityError.notTrusted
        }

        let screenBounds = CGDisplayBounds(CGMainDisplayID())
        let systemWide = AXUIElementCreateSystemWide()
        AXUIElementSetMessagingTimeout(systemWide, 0.05)

        var elementRef: AXUIElement?
        let err = AXUIElementCopyElementAtPosition(systemWide, Float(x), Float(y), &elementRef)
        guard err == .success, let element = elementRef else {
            let front = NSWorkspace.shared.frontmostApplication
            return AXElementInfo(
                role: "",
                title: "",
                label: "",
                value: nil,
                enabled: false,
                focused: false,
                bbox: nil,
                appName: front?.localizedName ?? "",
                pid: Int(front?.processIdentifier ?? 0)
            )
        }

        var pid: pid_t = 0
        AXUIElementGetPid(element, &pid)
        let appName = resolveAppName(pid: pid)
        return extractElementInfo(element, appName: appName, pid: Int(pid), screenBounds: screenBounds)
    }

    public func snapshot(
        maxDepth: Int = 5,
        maxNodes: Int = 120,
        timeoutMs: Int = 15
    ) throws -> AXSnapshotResult {
        guard Self.isTrusted() else {
            throw AccessibilityError.notTrusted
        }

        let clampedDepth = max(0, maxDepth)
        let clampedNodes = max(1, maxNodes)
        let clampedTimeoutMs = max(1, timeoutMs)
        let deadlineNs = DispatchTime.now().uptimeNanoseconds &+ UInt64(clampedTimeoutMs) * 1_000_000

        guard let frontApp = NSWorkspace.shared.frontmostApplication else {
            return AXSnapshotResult(appName: "", pid: 0, windowTitle: "", elements: [])
        }

        let pid = frontApp.processIdentifier
        let appName = frontApp.localizedName ?? ""
        let appElement = AXUIElementCreateApplication(pid)
        AXUIElementSetMessagingTimeout(appElement, min(0.05, Float(clampedTimeoutMs) / 1000.0))

        let screenBounds = CGDisplayBounds(CGMainDisplayID())
        var windowTitle = ""
        var rootElement: AXUIElement = appElement

        if let focusedWindowRaw = copyAttribute(appElement, kAXFocusedWindowAttribute),
           CFGetTypeID(focusedWindowRaw) == AXUIElementGetTypeID()
        {
            let focusedWindow = unsafeBitCast(focusedWindowRaw, to: AXUIElement.self)
            rootElement = focusedWindow
            if let titleStr = copyStringAttribute(focusedWindow, kAXTitleAttribute) {
                windowTitle = titleStr
            }
        } else if let windowsRaw = copyAttribute(appElement, kAXWindowsAttribute) as? [AnyObject],
                  let firstRaw = windowsRaw.first,
                  CFGetTypeID(firstRaw) == AXUIElementGetTypeID()
        {
            let firstWin = unsafeBitCast(firstRaw, to: AXUIElement.self)
            rootElement = firstWin
            if let titleStr = copyStringAttribute(firstWin, kAXTitleAttribute) {
                windowTitle = titleStr
            }
        }

        var elements: [AXElementInfo] = []
        elements.reserveCapacity(min(clampedNodes, 128))

        var queue: [(element: AXUIElement, depth: Int)] = [(rootElement, 0)]
        var head = 0
        var visited: [CFHashCode: [AXUIElement]] = [:]

        func markVisited(_ el: AXUIElement) -> Bool {
            let h = CFHash(el)
            if let bucket = visited[h] {
                for existing in bucket where CFEqual(existing, el) {
                    return false
                }
                visited[h]?.append(el)
                return true
            }
            visited[h] = [el]
            return true
        }

        _ = markVisited(rootElement)

        while head < queue.count
            && elements.count < clampedNodes
            && DispatchTime.now().uptimeNanoseconds < deadlineNs
        {
            let item = queue[head]
            head += 1

            let info = extractElementInfo(
                item.element,
                appName: appName,
                pid: Int(pid),
                screenBounds: screenBounds
            )
            elements.append(info)

            if elements.count >= clampedNodes || item.depth >= clampedDepth {
                continue
            }
            if DispatchTime.now().uptimeNanoseconds >= deadlineNs {
                break
            }

            if let childrenRaw = copyAttribute(item.element, kAXChildrenAttribute) as? [AnyObject] {
                for childRaw in childrenRaw {
                    if DispatchTime.now().uptimeNanoseconds >= deadlineNs {
                        break
                    }
                    if queue.count >= clampedNodes * 3 {
                        break
                    }
                    guard CFGetTypeID(childRaw) == AXUIElementGetTypeID() else { continue }
                    let child = unsafeBitCast(childRaw, to: AXUIElement.self)
                    if markVisited(child) {
                        queue.append((child, item.depth + 1))
                    }
                }
            }
        }

        return AXSnapshotResult(
            appName: appName,
            pid: Int(pid),
            windowTitle: windowTitle,
            elements: elements
        )
    }

    private func resolveAppName(pid: pid_t) -> String {
        guard pid > 0 else { return "" }
        lock.lock()
        if let cached = cachedAppNames[pid] {
            lock.unlock()
            return cached
        }
        lock.unlock()

        let name = NSRunningApplication(processIdentifier: pid)?.localizedName ?? ""
        if !name.isEmpty {
            lock.lock()
            cachedAppNames[pid] = name
            lock.unlock()
        }
        return name
    }

    private func extractElementInfo(
        _ element: AXUIElement,
        appName: String,
        pid: Int,
        screenBounds: CGRect
    ) -> AXElementInfo {
        let role = copyStringAttribute(element, kAXRoleAttribute) ?? ""
        let title = copyStringAttribute(element, kAXTitleAttribute) ?? ""
        let desc = copyStringAttribute(element, kAXDescriptionAttribute) ?? ""
        let placeholder = copyStringAttribute(element, kAXPlaceholderValueAttribute) ?? ""
        let value = copyValueString(element)
        let enabled = copyBoolAttribute(element, kAXEnabledAttribute) ?? true
        let focused = copyBoolAttribute(element, kAXFocusedAttribute) ?? false

        let label: String
        if !title.isEmpty {
            label = title
        } else if !desc.isEmpty {
            label = desc
        } else if !placeholder.isEmpty {
            label = placeholder
        } else if let value, !value.isEmpty {
            label = value
        } else {
            label = ""
        }

        var bbox: [Double]? = nil
        if let pos = copyCGPoint(element, kAXPositionAttribute),
           let size = copyCGSize(element, kAXSizeAttribute),
           size.width > 0,
           size.height > 0,
           screenBounds.width > 0,
           screenBounds.height > 0
        {
            let x0 = (pos.x - screenBounds.origin.x) / screenBounds.width
            let y0 = (pos.y - screenBounds.origin.y) / screenBounds.height
            let x1 = (pos.x + size.width - screenBounds.origin.x) / screenBounds.width
            let y1 = (pos.y + size.height - screenBounds.origin.y) / screenBounds.height
            bbox = [Double(x0), Double(y0), Double(x1), Double(y1)]
        }

        return AXElementInfo(
            role: role,
            title: title,
            label: label,
            value: value,
            enabled: enabled,
            focused: focused,
            bbox: bbox,
            appName: appName,
            pid: pid
        )
    }

    private func copyAttribute(_ element: AXUIElement, _ attribute: String) -> CFTypeRef? {
        var raw: CFTypeRef?
        let err = AXUIElementCopyAttributeValue(element, attribute as CFString, &raw)
        guard err == .success else { return nil }
        return raw
    }

    private func copyStringAttribute(_ element: AXUIElement, _ attribute: String) -> String? {
        guard let raw = copyAttribute(element, attribute) else { return nil }
        if let str = raw as? String {
            return str
        }
        return nil
    }

    private func copyBoolAttribute(_ element: AXUIElement, _ attribute: String) -> Bool? {
        guard let raw = copyAttribute(element, attribute) else { return nil }
        if let num = raw as? NSNumber {
            return num.boolValue
        }
        return nil
    }

    private func copyValueString(_ element: AXUIElement) -> String? {
        guard let raw = copyAttribute(element, kAXValueAttribute) else { return nil }
        if let str = raw as? String {
            if str.count > 256 {
                return String(str.prefix(256))
            }
            return str
        }
        if let num = raw as? NSNumber {
            return num.stringValue
        }
        return nil
    }

    private func copyCGPoint(_ element: AXUIElement, _ attribute: String) -> CGPoint? {
        guard let raw = copyAttribute(element, attribute),
              CFGetTypeID(raw) == AXValueGetTypeID()
        else {
            return nil
        }
        let axVal = unsafeBitCast(raw, to: AXValue.self)
        guard AXValueGetType(axVal) == .cgPoint else { return nil }
        var point = CGPoint.zero
        guard AXValueGetValue(axVal, .cgPoint, &point) else { return nil }
        return point
    }

    private func copyCGSize(_ element: AXUIElement, _ attribute: String) -> CGSize? {
        guard let raw = copyAttribute(element, attribute),
              CFGetTypeID(raw) == AXValueGetTypeID()
        else {
            return nil
        }
        let axVal = unsafeBitCast(raw, to: AXValue.self)
        guard AXValueGetType(axVal) == .cgSize else { return nil }
        var size = CGSize.zero
        guard AXValueGetValue(axVal, .cgSize, &size) else { return nil }
        return size
    }
}

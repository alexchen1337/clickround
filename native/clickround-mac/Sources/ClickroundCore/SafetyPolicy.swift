import Foundation

public struct SafetyAssessment: Sendable, Equatable, Codable {
    public let isDestructive: Bool
    public let reason: String?

    public init(isDestructive: Bool, reason: String? = nil) {
        self.isDestructive = isDestructive
        self.reason = reason
    }
}

public enum SafetyPolicy {
    private static let destructiveSingleKeywords: [String] = [
        "delete",
        "remove",
        "erase",
        "format",
        "send",
        "submit",
        "publish",
        "purchase",
        "pay",
        "checkout",
        "transfer",
        "shutdown",
        "restart",
        "quit",
        "reset",
    ]

    private static let destructivePhrases: [String] = [
        "empty trash",
        "shut down",
    ]

    private static let trashSensitiveApps: Set<String> = [
        "finder",
        "mail",
        "apple mail",
    ]

    public static func assessLabel(_ label: String) -> SafetyAssessment {
        let normalized = normalizeText(label)
        guard !normalized.isEmpty else {
            return SafetyAssessment(isDestructive: false, reason: nil)
        }

        for phrase in destructivePhrases {
            if containsPhrase(normalized, phrase: phrase) {
                return SafetyAssessment(
                    isDestructive: true,
                    reason: "Destructive action label matched '\(phrase)'"
                )
            }
        }

        let tokens = Set(tokenize(normalized))
        for keyword in destructiveSingleKeywords {
            if tokens.contains(keyword) {
                return SafetyAssessment(
                    isDestructive: true,
                    reason: "Destructive action label matched '\(keyword)'"
                )
            }
        }

        return SafetyAssessment(isDestructive: false, reason: nil)
    }

    public static func assessKeyCombo(combo: String, appName: String? = nil) -> SafetyAssessment {
        let parts = combo
            .split(separator: "+")
            .map { String($0).trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
        return assessKeyCombo(keys: parts, appName: appName)
    }

    public static func assessKeyCombo(keys: [String], appName: String? = nil) -> SafetyAssessment {
        var hasCmd = false
        var hasShift = false
        var hasOption = false
        var hasCtrl = false
        var primaryKeys = Set<String>()

        for raw in keys {
            let token = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            switch token {
            case "cmd", "command", "super", "meta":
                hasCmd = true
            case "shift":
                hasShift = true
            case "opt", "option", "alt":
                hasOption = true
            case "ctrl", "control":
                hasCtrl = true
            case "esc", "escape":
                primaryKeys.insert("esc")
            case "del", "delete", "forwarddelete":
                primaryKeys.insert("delete")
            case "backspace":
                primaryKeys.insert("backspace")
            default:
                primaryKeys.insert(token)
            }
        }

        if hasCmd && !hasShift && !hasOption && !hasCtrl && primaryKeys.contains("q") {
            return SafetyAssessment(
                isDestructive: true,
                reason: "Dangerous hotkey: cmd+q quits the active application"
            )
        }

        if hasCmd && hasShift && (primaryKeys.contains("delete") || primaryKeys.contains("backspace")) {
            return SafetyAssessment(
                isDestructive: true,
                reason: "Dangerous hotkey: cmd+shift+delete empties trash or permanently deletes"
            )
        }

        if hasCmd && hasOption && primaryKeys.contains("esc") {
            return SafetyAssessment(
                isDestructive: true,
                reason: "Dangerous hotkey: cmd+option+esc triggers Force Quit"
            )
        }

        if hasCmd && !hasShift && !hasOption && !hasCtrl
            && (primaryKeys.contains("backspace") || primaryKeys.contains("delete"))
        {
            let normalizedApp = appName?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() ?? ""
            if trashSensitiveApps.contains(normalizedApp) {
                return SafetyAssessment(
                    isDestructive: true,
                    reason: "Dangerous hotkey: cmd+backspace moves items to Trash in \(appName ?? normalizedApp)"
                )
            }
        }

        return SafetyAssessment(isDestructive: false, reason: nil)
    }

    public static func assessAction(
        label: String? = nil,
        keys: [String]? = nil,
        appName: String? = nil
    ) -> SafetyAssessment {
        if let keys, !keys.isEmpty {
            let keyAssessment = assessKeyCombo(keys: keys, appName: appName)
            if keyAssessment.isDestructive {
                return keyAssessment
            }
        }
        if let label, !label.isEmpty {
            let labelAssessment = assessLabel(label)
            if labelAssessment.isDestructive {
                return labelAssessment
            }
        }
        return SafetyAssessment(isDestructive: false, reason: nil)
    }

    private static func normalizeText(_ text: String) -> String {
        let lower = text.lowercased()
        let tokens = tokenize(lower)
        return tokens.joined(separator: " ")
    }

    private static func tokenize(_ text: String) -> [String] {
        text.components(separatedBy: CharacterSet.alphanumerics.inverted)
            .filter { !$0.isEmpty }
    }

    private static func containsPhrase(_ normalizedSpaceJoined: String, phrase: String) -> Bool {
        if normalizedSpaceJoined == phrase {
            return true
        }
        return normalizedSpaceJoined.hasPrefix(phrase + " ")
            || normalizedSpaceJoined.hasSuffix(" " + phrase)
            || normalizedSpaceJoined.contains(" " + phrase + " ")
    }
}

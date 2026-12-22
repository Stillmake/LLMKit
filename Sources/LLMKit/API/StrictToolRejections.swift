import Foundation

/// Claude can reject a strict schema before streaming or fail to follow it during generation.
/// Only preferred strict tools are relaxed for subsequent requests in the same session.
enum StrictToolRejections {
    private static let state = State()

    static func reason(for message: String) -> String? {
        if message.contains("The compiled grammar is too large")
            || message.contains("Too many strict tools (")
            || message.contains("Schemas contains too many parameters with union types (") {
            return "strict_tool_limits_exceeded"
        }
        if message.contains("is not supported, because it is not a JSON Schema keyword") {
            return "strict_tool_schema_unsupported"
        }
        return nil
    }

    static func markRejected(_ sessionId: String?) {
        guard let sessionId else { return }
        state.mark(sessionId)
    }

    /// Returns true when an earlier request of this session had its strict tools rejected.
    static func hasRejected(_ sessionId: String?) -> Bool {
        guard let sessionId else { return false }
        return state.contains(sessionId)
    }

    /// Frees one session, or all sessions when `sessionId` is nil.
    static func clear(_ sessionId: String?) {
        state.clear(sessionId)
    }

    private final class State: @unchecked Sendable {
        private let lock = NSLock()
        private var sessions: Set<String> = []
        private var order: [String] = []
        private let maximumEntries = 10_000

        func mark(_ sessionId: String) {
            lock.lock()
            defer { lock.unlock() }
            if sessions.insert(sessionId).inserted {
                order.append(sessionId)
            }
            while order.count > maximumEntries {
                sessions.remove(order.removeFirst())
            }
        }

        func contains(_ sessionId: String) -> Bool {
            lock.lock()
            defer { lock.unlock() }
            return sessions.contains(sessionId)
        }

        func clear(_ sessionId: String?) {
            lock.lock()
            defer { lock.unlock() }
            guard let sessionId else {
                sessions.removeAll()
                order.removeAll()
                return
            }
            sessions.remove(sessionId)
            order.removeAll { $0 == sessionId }
        }
    }
}

import Foundation

/// The `User-Agent` sent to providers:
/// - `detailed`: `pi/<version> (<platform>; <arch>)`. pi-ai's Node.js runtime field has no equivalent here.
/// - `short`: `pi`.
/// - `custom`: the given value.
public enum UserAgentMode: Codable, Sendable, Hashable {
    case short
    case detailed
    case custom(String)

    // pi-ai's JSON shape: `"short"`, `"detailed"`, or `{ "custom": "<value>" }`.
    private enum CodingKeys: String, CodingKey { case custom }

    public init(from decoder: any Decoder) throws {
        if let mode = try? decoder.singleValueContainer().decode(String.self) {
            switch mode {
            case "short": self = .short
            case "detailed": self = .detailed
            default: throw DecodingError.dataCorrupted(.init(codingPath: decoder.codingPath, debugDescription: "Unknown user agent mode: \(mode)"))
            }
        } else {
            self = .custom(try decoder.container(keyedBy: CodingKeys.self).decode(String.self, forKey: .custom))
        }
    }

    public func encode(to encoder: any Encoder) throws {
        switch self {
        case .short:
            var container = encoder.singleValueContainer()
            try container.encode("short")
        case .detailed:
            var container = encoder.singleValueContainer()
            try container.encode("detailed")
        case .custom(let value):
            var container = encoder.container(keyedBy: CodingKeys.self)
            try container.encode(value, forKey: .custom)
        }
    }
}

/// Who requests are attributed to. `ClientIdentity.attributionHeaders(for:)` maps the fields to each provider's headers.
public struct ClientAttribution: Codable, Sendable, Hashable {
    /// App name: OpenRouter app title, NVIDIA invoke origin (first letter upper-cased), OpenCode client.
    public var name: String
    /// App URL: OpenRouter `HTTP-Referer`, the app's identity in OpenRouter's rankings, grouped by origin.
    public var url: String
    /// App categories, e.g. `["cli-agent"]`: OpenRouter `X-OpenRouter-Categories`, comma-separated.
    public var categories: [String]?

    public init(name: String, url: String, categories: [String]? = nil) {
        self.name = name
        self.url = url
        self.categories = categories
    }

    /// pi's attribution, used by pi-agent-core, pi-durable, and the coding agent.
    public static let pi = ClientAttribution(name: "pi", url: "https://pi.dev", categories: ["cli-agent"])
}

/// How LLMKit identifies the calling app to providers. Ports pi-ai's `utils/identity.ts`. Every field is
/// optional; absent fields use pi-ai's defaults: a detailed `User-Agent` with pi-ai's version and no attribution headers.
public struct ClientIdentity: Codable, Sendable, Hashable {
    static let portedPiAIVersion = "1.11.0"

    /// Default: `.detailed`.
    public var userAgent: UserAgentMode?
    /// Provider attribution headers. Absent: none.
    public var attribution: ClientAttribution?
    /// Version in the detailed `User-Agent`. Default: the pi-ai version the port tracks.
    public var version: String?
    /// Client token for pi.dev and its subdomains. An empty string omits the token.
    public var client: String?

    public init(userAgent: UserAgentMode? = nil, attribution: ClientAttribution? = nil, version: String? = nil, client: String? = nil) {
        self.userAgent = userAgent
        self.attribution = attribution
        self.version = version
        self.client = client
    }

    /// The `User-Agent` for requests to pi.dev.
    public var formattedUserAgent: String {
        userAgentValue(client: client ?? "pi-ai")
    }

    private func userAgentValue(client: String) -> String {
        let suffix = client.isEmpty ? "" : " " + client
        switch userAgent ?? .detailed {
        case .custom(let value): return value
        case .short: return "pi" + suffix
        case .detailed:
            #if os(macOS)
            let platform = "darwin"
            #elseif os(iOS)
            let platform = "ios"
            #elseif os(visionOS)
            let platform = "visionos"
            #elseif os(watchOS)
            let platform = "watchos"
            #elseif os(tvOS)
            let platform = "tvos"
            #else
            let platform = "linux"
            #endif
            #if arch(arm64)
            let arch = "arm64"
            #else
            let arch = "x64"
            #endif
            return "pi/\(version ?? Self.portedPiAIVersion) (\(platform); \(arch))" + suffix
        }
    }

    /// Provider attribution headers of this identity for a request target. Empty when attribution is off.
    public func attributionHeaders(for model: Model) -> [String: String] {
        guard let attribution else { return [:] }
        if Self.isOpenRouter(model) {
            var headers = ["HTTP-Referer": attribution.url, "X-OpenRouter-Title": attribution.name]
            if let categories = attribution.categories, !categories.isEmpty {
                headers["X-OpenRouter-Categories"] = categories.joined(separator: ",")
            }
            return headers
        }
        // NVIDIA expects a capitalized origin, such as `Pi`.
        if model.provider == "nvidia" || URL(string: model.baseURL)?.host == "integrate.api.nvidia.com" {
            return ["X-BILLING-INVOKE-ORIGIN": attribution.name.prefix(1).uppercased() + attribution.name.dropFirst()]
        }
        if Self.isOpenCode(model) { return ["x-opencode-client": attribution.name] }
        return [:]
    }

    /// Default headers this identity adds to a request: `User-Agent` and provider attribution. Requests apply
    /// them below adapter, model, and caller headers, so configured headers override them and `nil` caller
    /// headers remove them.
    public func headers(for model: Model) -> [String: String] {
        let host = URL(string: model.baseURL)?.host?.lowercased()
        let firstParty = host == "pi.dev" || host?.hasSuffix(".pi.dev") == true
        let agent = firstParty ? formattedUserAgent : userAgentValue(client: "")
        return attributionHeaders(for: model).merging(["User-Agent": agent]) { $1 }
    }

    /// OpenCode's per-conversation routing header for requests to OpenCode, including custom providers pointing
    /// at it. `nil` without a session or for other targets.
    static func openCodeSessionHeaders(for model: Model, sessionId: String?) -> [String: String]? {
        guard let sessionId, !sessionId.isEmpty, isOpenCode(model) else { return nil }
        return ["x-opencode-session": sessionId]
    }

    private static func isOpenRouter(_ model: Model) -> Bool {
        model.provider == "openrouter" || model.baseURL.contains("openrouter.ai")
    }

    private static func isOpenCode(_ model: Model) -> Bool {
        ["opencode", "opencode-go"].contains(model.provider) || URL(string: model.baseURL)?.host == "opencode.ai"
    }
}

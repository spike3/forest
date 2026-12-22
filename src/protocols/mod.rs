//! 三种协议独立负责 JSON 映射。历史配对和 ID 投影规则由 history 共享。
mod chat;
mod history;
mod messages;
mod responses;

pub use chat::ChatCompletionsAdapter;
pub use messages::MessagesAdapter;
pub use responses::ResponsesAdapter;

"""能源 Agent 会话管理前端回归检查。"""

from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
APP_JS = (ROOT / 'frontend' / 'static' / 'js' / 'app.js').read_text(encoding='utf-8')
INDEX_HTML = (ROOT / 'frontend' / 'index.html').read_text(encoding='utf-8')
STYLE_CSS = (ROOT / 'frontend' / 'static' / 'css' / 'style.css').read_text(encoding='utf-8')


class FrontendSessionManagementTests(unittest.TestCase):
    def test_local_chat_can_be_cleared_from_ui_and_storage(self):
        self.assertIn('@click="clearLocalChat"', INDEX_HTML)
        self.assertIn('chatMsgs.value = []', APP_JS)
        self.assertIn("localStorage.removeItem('zhiluan-local-chat')", APP_JS)
        self.assertIn("localStorage.removeItem('zhiluan-chat-messages')", APP_JS)

    def test_session_menu_supports_button_and_context_click(self):
        self.assertIn('@contextmenu="openAgentSessionMenu($event, session)"', INDEX_HTML)
        self.assertIn('@click.stop="openAgentSessionMenu($event, session)"', INDEX_HTML)
        self.assertIn('class="agent-session-context"', INDEX_HTML)

    def test_rename_validates_and_persists_title(self):
        self.assertIn("window.prompt('重命名会话'", APP_JS)
        self.assertIn("if (!cleaned)", APP_JS)
        self.assertIn('session.title = cleaned.slice(0, 40)', APP_JS)
        self.assertIn('persistAgentSessions();', APP_JS)

    def test_delete_has_confirmation_and_running_task_guard(self):
        self.assertIn('agentBusy.value && session.id === activeAgentSessionId.value', APP_JS)
        self.assertIn('window.confirm(`删除会话', APP_JS)
        self.assertIn('agentSessions.value.splice(removedIndex, 1)', APP_JS)

    def test_deleting_last_session_creates_replacement(self):
        self.assertIn(
            'if (!agentSessions.value.length) agentSessions.value.push(makeAgentSession());',
            APP_JS,
        )
        self.assertIn('const nextIndex = Math.min(removedIndex, agentSessions.value.length - 1)', APP_JS)

    def test_menu_matches_project_visual_language(self):
        self.assertIn('.agent-session-context {', STYLE_CSS)
        self.assertIn('.agent-session-context::before', STYLE_CSS)
        self.assertIn('.agent-session-more:hover', STYLE_CSS)


if __name__ == '__main__':
    unittest.main()

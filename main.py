import numpy as np
import asyncio
from pyscript import document
from pyodide.ffi import create_proxy

# 导入你写的五子棋 AI 环境
from student import Search
from gomoku import check_win, is_board_full

# 游戏常量
EMPTY, PLAYER, AI, SKILL_P, SKILL_A = 0, 1, 2, 3, 4

# 全局状态变量
board = np.zeros((11, 11), dtype=int)
current_player = AI
game_over = False
skill_mode = False
skill_used = False
ai_agent = Search(AI)

# 获取网页上的 HTML 元素
board_el = document.getElementById("board")
status_el = document.getElementById("status")
btn_skill = document.getElementById("btn-skill")
loading_el = document.getElementById("loading")


def init_ui():
    """初始化网页棋盘格子"""
    board_el.innerHTML = ""
    for r in range(11):
        for c in range(11):
            div = document.createElement("div")
            div.className = "cell"
            div.id = f"cell-{r}-{c}"
            # 给每个格子绑定点击事件
            div.addEventListener("click", create_proxy(lambda e, r=r, c=c: on_click(r, c)))
            board_el.appendChild(div)

    loading_el.style.display = "none"  # 隐藏加载提示
    update_status("游戏开始！AI 正在思考第一步...")
    render()

    # 如果设置了 AI 先手，初始化一结束就立刻触发 AI 回合
    if current_player == AI:
        asyncio.ensure_future(ai_turn())


def render():
    """根据 numpy 数组，渲染网页上的棋子"""
    for r in range(11):
        for c in range(11):
            div = document.getElementById(f"cell-{r}-{c}")
            val = board[r][c]
            if val == EMPTY:
                div.innerText = ""
            elif val == PLAYER:
                div.innerText = "⚫"
            elif val == AI:
                div.innerText = "⚪"
            elif val == SKILL_P:
                div.innerText = "🔶"
            elif val == SKILL_A:
                div.innerText = "🔷"


def update_status(msg):
    status_el.innerText = msg


async def ai_turn():
    """AI 的回合 (使用 async 避免彻底卡死网页渲染)"""
    global current_player, game_over

    update_status("🤖 AI 正在深度思考中... (网页可能短暂无响应)")
    # 暂停0.1秒，强行让浏览器把上面的字显示出来
    await asyncio.sleep(0.1)

    # 真正调用你的 Alpha-Beta 剪枝 AI
    move, skill = ai_agent.make_move(board.copy())

    # 1. AI 释放技能
    if skill is not None:
        sr, sc = skill
        board[sr][sc] = SKILL_A

    # 2. AI 落子
    if move is not None:
        mr, mc = move
        if board[mr][mc] == SKILL_P:
            game_over = True
            update_status("🎉 AI 尝试下在你的封锁区，AI 违规判负！")
            render()
            return

        board[mr][mc] = AI
        if check_win(board, mr, mc):
            game_over = True
            update_status("💀 AI 获胜了，人类的荣耀需要你守护！")
        elif is_board_full(board):
            game_over = True
            update_status("🤝 平局！棋逢对手。")

    # AI 走完后，清除玩家上一回合留下的技能封锁
    board[board == SKILL_P] = EMPTY

    if not game_over:
        current_player = PLAYER
        update_status("轮到你了 (⚫黑子)")
    render()


def on_click(r, c):
    """玩家点击格子的处理逻辑"""
    global current_player, game_over, skill_mode, skill_used

    # 🌟【拦截锁 1】如果游戏结束，或者当前根本不是玩家的回合（比如AI正在思考），直接屏蔽点击！
    if game_over or current_player != PLAYER:
        return

    # 如果正在放技能
    if skill_mode:
        if board[r][c] == EMPTY or board[r][c] == SKILL_A:  # 允许技能覆盖对手的技能
            board[r][c] = SKILL_P
            skill_used = True
            skill_mode = False
            btn_skill.innerText = "🚫 技能本局已使用"
            btn_skill.disabled = True
            render()
        else:
            update_status("⚠️ 技能只能放空位或对手的技能点上！")
        return

    # 正常下棋
    if board[r][c] in [SKILL_A, PLAYER, AI]:
        return

    # 玩家落子，清除 AI 的技能封锁
    board[board == SKILL_A] = EMPTY
    board[r][c] = PLAYER
    render()

    if check_win(board, r, c):
        game_over = True
        update_status("🎉 恭喜！你战胜了 AI！")
        return
    elif is_board_full(board):
        game_over = True
        update_status("🤝 平局！")
        return

    # 玩家下完，立刻将控制权交给 AI，并触发异步思考
    current_player = AI
    asyncio.ensure_future(ai_turn())


def toggle_skill(*args):
    """技能按钮点击事件"""
    global skill_mode
    if skill_used or game_over or current_player != PLAYER: return
    skill_mode = not skill_mode
    btn_skill.innerText = "❌ 取消释放" if skill_mode else "🌟 释放【无中生有】"


def restart(*args):
    """重新开始按钮逻辑"""
    global board, current_player, game_over, skill_mode, skill_used, ai_agent

    # 1. 彻底清空棋盘和玩家状态
    board = np.zeros((11, 11), dtype=int)
    current_player = AI  # 设定 AI 先手
    game_over = False
    skill_mode = False
    skill_used = False

    # 2. 重置技能按钮状态
    btn_skill.innerText = "🌟 释放【无中生有】"
    btn_skill.disabled = False

    # 3. 重新实例化一个全新的 AI (重置其技能使用记录)
    ai_agent = Search(AI)

    # 4. 更新UI并渲染空棋盘
    update_status("🔄 游戏重新开始！AI 正在思考首发落子...")
    render()

    # 🌟【核心修复】立即触发 AI 的回合任务！
    if current_player == AI:
        asyncio.ensure_future(ai_turn())


# 给按钮绑定事件 (用 create_proxy 包装给 JS)
btn_skill.addEventListener("click", create_proxy(toggle_skill))
document.getElementById("btn-restart").addEventListener("click", create_proxy(restart))

# 启动游戏
init_ui()
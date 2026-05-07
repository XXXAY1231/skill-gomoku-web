from agent import Agent
import numpy as np


class Search(Agent):
    def __init__(self, player):
        super().__init__(player)

        # 搜索深度
        self.depth = 3

        # 每层最多搜索多少个候选点
        self.max_branch = 10

        # 技能是否还可用
        self.skill_available = True

        # 极大值
        self.INF = 10 ** 12

    def make_move(self, board):
        """
        主决策函数：
        1. 找候选点
        2. 检查我方是否一步赢
        3. 检查对方是否一步赢
        4. 使用 minimax 搜索
        5. 决定是否释放技能
        """
        #1.找候选点
        board = np.array(board)
        candidates = self.get_candidates(board,add_important=True)
        if len(candidates) == 0:
            return None,None

        #2.战术检查 1:检查我方是否一步赢
        for move in candidates:
            x, y = move
            new_board = board.copy()
            new_board[x][y] = self.player

            if self.has_five(new_board, x, y, self.player):
                return move, None

        # 战术检查 2: 检查对方是否一步赢（必须防守）
        opponent_wins = self.find_winning_moves(board, self.opponent)

        if len(opponent_wins) == 1:
            return opponent_wins[0], None

        if len(opponent_wins) >= 2:
            move = opponent_wins[0]
            skill = None

            if self.skill_available:
                for p in opponent_wins[1:]:
                    if p != move and self.is_valid_skill_target(board, p):
                        skill = p
                        break

            if skill is not None:
                self.skill_available = False
                return move, skill
            else:
                return move, None
        # 战术检查 3：我方能制造双杀，优先下
        move, skill = self.find_my_double_threat(board, candidates)
        if move is not None:
            if skill is not None:
                self.skill_available = False
            return move, skill

        # 战术检查 4：对手能制造双杀，优先防
        move = self.find_opponent_double_threat_block(board, candidates)
        if move is not None:
            return move, None

        # 战术检查 5：我方能形成强四，优先下
        move = self.find_strong_four_move(board, self.player, candidates)
        if move is not None:
            skill = self.choose_skill(board, move)
            if skill is not None:
                self.skill_available = False
            return move, skill

        # 战术检查 6：对手能形成强四，优先堵
        move = self.find_strong_four_move(board, self.opponent, candidates)
        if move is not None:
            return move, None

        # 3. 搜索
        best_score=-self.INF
        best_move = candidates[0]

        ordered_candidates = self.order_moves(board, candidates, self.player)
        ordered_candidates = ordered_candidates[:self.max_branch]

        for move in ordered_candidates:
            x, y = move
            new_board = board.copy()
            new_board[x][y] = self.player
            if self.has_five(new_board, x, y, self.player):
                score = self.INF
            else:
                score = self.minimax(new_board,
                                     self.depth-1,
                                     False,
                                     -self.INF,
                                     self.INF)
            if score > best_score:
                best_score = score
                best_move = move
        skill = self.choose_skill(board, best_move)
        if skill != None:
            self.skill_available = False
        return best_move, skill

    def get_candidates(self, board, add_important=True):
        """
        生成候选落子点：
        前期：已有棋子周围 2 格
        中后期：已有棋子周围 1 格
        额外加入双方一步胜点，避免漏掉关键威胁。
        """
        n=len(board)
        stones = []
        for i in range(n):
            for j in range(n):
                if board[i][j]==self.player or board[i][j]==self.opponent:
                    stones.append([i,j])
        if len(stones)==0:
            center = n//2
            return [(center,center)]
        stone_count = len(stones)

        if stone_count <= 8:
            radius = 2
        else:
            radius = 1

        candidates = set()
        for x, y in stones:
            for dx in range(-radius,radius+1):
                for dy in range(-radius,radius+1):
                    nx = x + dx
                    ny = y + dy

                    if 0<=nx<n and 0<=ny<n and board[nx][ny]==0:
                        candidates.add((nx,ny))
        important = self.get_important_moves(board)

        if add_important:
            important = self.get_important_moves(board)

            for p in important:
                x, y = p
                if 0 <= x < n and 0 <= y < n and board[x][y] == 0:
                    candidates.add(p)
        return list(candidates)

    def get_important_moves(self, board):
        """
        额外加入双方的一步胜点。
        防止 radius=1 时漏掉必须下的关键位置。
        """
        moves = set()

        my_wins = self.find_winning_moves_simple(board, self.player)
        opp_wins = self.find_winning_moves_simple(board, self.opponent)

        for p in my_wins:
            moves.add(p)

        for p in opp_wins:
            moves.add(p)

        return moves

    def find_winning_moves_simple(self, board, player):
        """
        简化版一步胜点搜索：
        不调用 get_candidates，避免递归。
        只遍历所有空位。
        """
        n = len(board)
        wins = []

        for i in range(n):
            for j in range(n):
                if board[i][j] != 0:
                    continue

                board2 = board.copy()
                board2[i][j] = player

                if self.has_five(board2, i, j, player):
                    wins.append((i, j))

        return wins

    def minimax(self, board, depth, maximizing, alpha, beta):
        """
        Minimax + Alpha-Beta 剪枝。
        maximizing=True 表示我方回合。
        maximizing=False 表示对手回合。
        """
        if depth == 0:
            return self.evaluate(board)

        candidates = self.get_candidates(board,add_important=False)
        if len(candidates) == 0:
            return self.evaluate(board)

        if maximizing:
            value = -self.INF

            ordered_candidates = self.order_moves(board, candidates, self.player)
            ordered_candidates = ordered_candidates[:self.max_branch]

            for move in ordered_candidates:
                x, y = move
                new_board = board.copy()
                new_board[x][y] = self.player

                if self.has_five(new_board, x, y, self.player):
                    return self.INF

                score = self.minimax(
                    new_board,
                    depth - 1,
                    False,
                    alpha,
                    beta
                )

                value = max(value, score)
                alpha = max(alpha, value)

                if alpha >= beta:
                    break

            return value

        else:
            value = self.INF

            ordered_candidates = self.order_moves(board, candidates, self.opponent)
            ordered_candidates = ordered_candidates[:self.max_branch]

            for move in ordered_candidates:
                x, y = move
                new_board = board.copy()
                new_board[x][y] = self.opponent

                if self.has_five(new_board, x, y, self.opponent):
                    return -self.INF

                score = self.minimax(
                    new_board,
                    depth - 1,
                    True,
                    alpha,
                    beta
                )

                value = min(value, score)
                beta = min(beta, value)

                if alpha >= beta:
                    break

            return value

    def evaluate(self, board):
        """
        总局面评估：
        我方分数 - 对方分数。
        """
        my_score = self.evaluate_player(board, self.player)
        opponent_score = self.evaluate_player(board, self.opponent)
    #加权，更重视防守
        return my_score - 1.3 * opponent_score

    def evaluate_player(self, board, player):
        """
        使用棋型识别来评估某一方局面。
        扫描横、竖、两个对角线方向上的长度 6 窗口。
        """
        n=len(board)
        score = 0

        for i in range(n):
            for j in range(n-5):
                line=[]
                for k in range(6):
                    line.append(board[i][j+k])
                score += self.score_pattern(line, player)

        for i in range(n - 5):
            for j in range(n):
                line = []
                for k in range(6):
                    line.append(board[i + k][j])
                score += self.score_pattern(line, player)
        #左上右下
        for i in range(n - 5):
            for j in range(n - 5):
                line = []
                for k in range(6):
                    line.append(board[i + k][j + k])
                score += self.score_pattern(line, player)

        #右上左下
        for i in range(n - 5):
            for j in range(5, n):
                line = []
                for k in range(6):
                    line.append(board[i + k][j - k])
                score += self.score_pattern(line, player)
        score += self.evaluate_five_windows(board, player)
        return score

    def evaluate_five_windows(self, board, player):
        """
        扫描长度 5 的窗口，主要用于识别五连、冲四等基础情况。
        """
        n = len(board)
        score = 0

        # 横向
        for i in range(n):
            for j in range(n - 4):
                line = []
                for k in range(5):
                    line.append(board[i][j + k])
                score += self.score_five_line(line, player)

        # 纵向
        for i in range(n - 4):
            for j in range(n):
                line = []
                for k in range(5):
                    line.append(board[i + k][j])
                score += self.score_five_line(line, player)

        # 左上到右下
        for i in range(n - 4):
            for j in range(n - 4):
                line = []
                for k in range(5):
                    line.append(board[i + k][j + k])
                score += self.score_five_line(line, player)

        # 右上到左下
        for i in range(n - 4):
            for j in range(4, n):
                line = []
                for k in range(5):
                    line.append(board[i + k][j - k])
                score += self.score_five_line(line, player)

        return score

    def line_to_string(self, line, player):
        """
        把棋盘窗口转成字符串，方便识别棋型。
        X 表示当前 player 的棋子
        O 表示对手棋子
        . 表示空位或技能标记
        """
        opponent = 3 - player
        s = ""

        for cell in line:
            if cell == player:
                s += "X"
            elif cell == opponent:
                s += "O"
            else:
                # 0、3、4 都先近似看成空位
                s += "."

        return s

    def score_pattern(self, line, player):
        """
        对长度 6 的窗口进行棋型评分。
        """
        s = self.line_to_string(line, player)

        score = 0

        # 五连
        if "XXXXX" in s:
            score += 10000000

        # 活四：.XXXX.
        if ".XXXX." in s:
            score += 1000000

        # 冲四
        rush_four_patterns = [
            "XXXX.",
            ".XXXX",
            "XXX.X",
            "XX.XX",
            "X.XXX",
        ]

        for p in rush_four_patterns:
            if p in s:
                score += 100000

        # 活三
        live_three_patterns = [
            ".XXX.",
            ".XX.X.",
            ".X.XX.",
        ]

        for p in live_three_patterns:
            if p in s:
                score += 50000

        # 眠三
        sleep_three_patterns = [
            "OXXX.",
            ".XXXO",
            "XX.X",
            "X.XX",
        ]

        for p in sleep_three_patterns:
            if p in s:
                score += 10000

        # 活二
        live_two_patterns = [
            ".XX.",
            ".X.X.",
        ]

        for p in live_two_patterns:
            if p in s:
                score += 1000

        return score

    def score_line(self, line, player):
        return self.score_five_line(line, player)
    def score_five_line(self, line, player):
        """
        对长度为 5 的窗口打分。
        """
        opponent = 3 - player
        player_count = 0
        opponent_count = 0
        empty_count = 0
        for cell in line:
            if cell == player:
                player_count += 1
            elif cell == opponent:
                opponent_count += 1
            else:
                empty_count += 1
        if player_count > 0 and opponent_count > 0:
            return 0

        if player_count == 5:
            return 10000000

        if player_count == 4 and empty_count == 1:
            return 100000

        if player_count == 3 and empty_count == 2:
            return 10000

        if player_count == 2 and empty_count == 3:
            return 1000

        if player_count == 1 and empty_count == 4:
            return 10

        return 0

    def has_five(self, board, row, col, player):
        """
        判断 player 是否通过 row, col 这个位置形成五连。
        """
        rows, cols = len(board), len(board[0])
        directions = [
            (0,1),#水平
            (1,0),#竖直
            (1,1),#左上-右下
            (1,-1)#右上-左下
        ]
        for dx,dy in directions:
            count=1
            new_row=row
            new_col=col
            while True:
                new_row += dx
                new_col += dy
                if not(0<=new_row<rows and 0<=new_col<cols):
                    break
                if board[new_row][new_col]==player:
                    count+=1
                else:
                    break
            new_row = row
            new_col = col
            while True:
                new_row -= dx
                new_col -= dy
                if not(0<=new_row<rows and 0<=new_col<cols):
                    break
                if board[new_row][new_col]==player:
                    count+=1
                else:
                    break
            if count>=5:
                return True
        return False

    def find_winning_moves(self, board, player):
        """
        找出 player 当前所有一步能赢的位置。
        """
        winning_moves = []
        candidates = self.get_candidates(board,add_important=False)

        for move in candidates:
            x, y = move
            if board[x][y] != 0:
                continue
            board2 = board.copy()
            board2[x][y] = player

            if self.has_five(board2, x,y, player):
                winning_moves.append(move)
        return winning_moves

    def find_my_double_threat(self, board, candidates):
        """
        寻找我方能够制造双杀的落子。

        """
        for move in candidates:
            x, y = move

            if board[x][y] != 0:
                continue

            board2 = board.copy()
            board2[x][y] = self.player

            # 我方下完 move 后，下一步有哪些直接获胜点？
            my_next_wins = self.find_winning_moves(board2, self.player)

            if len(my_next_wins) >= 2:
                skill = None

                # 如果技能还在，可以封住其中一个我方必胜点
                # 这样对手下一回合不能堵这个点
                if self.skill_available:
                    for p in my_next_wins:
                        if p != move and self.is_valid_skill_target(board2, p):
                            skill = p
                            break

                return move, skill

        return None, None

    def find_opponent_double_threat_block(self, board, candidates):
        """
        寻找对手能够制造双杀的位置。

        """
        dangerous_moves = []

        for move in candidates:
            x, y = move

            if board[x][y] != 0:
                continue

            board2 = board.copy()
            board2[x][y] = self.opponent

            opponent_next_wins = self.find_winning_moves(board2, self.opponent)

            if len(opponent_next_wins) >= 2:
                dangerous_moves.append(move)

        if len(dangerous_moves) > 0:
            # 如果多个危险点，选排序后最重要的那个
            ordered = self.order_moves(board, dangerous_moves, self.player)
            if len(ordered) > 0:
                return ordered[0]
            return dangerous_moves[0]

        return None

    def find_strong_four_move(self, board, player, candidates):
        """
        强四，一步堵
        """
        best_move = None
        best_count = 0

        for move in candidates:
            x, y = move

            if board[x][y] != 0:
                continue

            board2 = board.copy()
            board2[x][y] = player

            next_wins = self.find_winning_moves(board2, player)

            if len(next_wins) > best_count:
                best_count = len(next_wins)
                best_move = move

        if best_count >= 1:
            return best_move

        return None
    def choose_skill(self, board, best_move):
        """
        根据 best_move 决定是否释放技能。
        保守技能策略：
        只有在明确有收益时才释放技能。

        使用技能的情况：
        1. 保杀：我方 best_move 下完后，我方下一步有必胜点
        2. 防杀：我方 best_move 下完后，对手下一步有唯一必胜点

        """
        if not self.skill_available:
            return None
        x,y = best_move

        # 先下best_move
        new_board = board.copy()
        new_board[x][y] = self.player

        # 如果我方这步下完后，自己有下一步必胜点，用技能保护
        my_wins = self.find_winning_moves(new_board, self.player)

        if len(my_wins) > 0:
            for p in my_wins:
                if p != best_move and self.is_valid_skill_target(new_board, p):
                    return p

        #如果我方这步下完后，对手有立即获胜点，封住
        opponent_wins = self.find_winning_moves(new_board, self.opponent)

        if len(opponent_wins) == 1:
            p = opponent_wins[0]
            if p != best_move and self.is_valid_skill_target(new_board, p):
                return p


        return None


    def is_valid_skill_target(self, board, pos):
        """
        判断技能目标是否合法。
        """
        x, y = pos
        n = len(board)

        if not (0 <= x < n and 0 <= y < n):
            return False

        if board[x][y] == self.player or board[x][y] == self.opponent:
            return False

        return board[x][y] == 0

    def local_score(self, board, row, col, player):
        """
        计算某个位置附近的局部价值。
        用于候选点排序，而不是最终局面评估。
        """
        n = len(board)
        total = 0

        directions = [
            (0, 1),  # 横向
            (1, 0),  # 纵向
            (1, 1),  # 左上-右下
            (1, -1),  # 右上-左下
        ]

        for dx, dy in directions:
            line = []

            # 取以 row, col 为中心，前后各 4 格，总共 9 格
            for k in range(-4, 5):
                x = row + dx * k
                y = col + dy * k

                if 0 <= x < n and 0 <= y < n:
                    line.append(board[x][y])
                else:
                    # 边界外用 -1 标记，后面跳过包含 -1 的窗口
                    line.append(-1)

            # 从长度 9 的局部线段中取所有长度为 5 的窗口
            for start in range(5):
                window = line[start:start + 5]

                if -1 in window:
                    continue

                total += self.score_line(window, player)

        return total

    def space_bonus(self, board, row, col, player):
        """
        计算某个位置对 player 的方向延展空间。
        空位和自己的棋子都算可延展；
        遇到对手棋子或边界停止。
        """
        n = len(board)
        opponent = 3 - player
        total = 0

        directions = [
            (0, 1),
            (1, 0),
            (1, 1),
            (1, -1),
        ]

        for dx, dy in directions:
            space_count = 1
            own_count = 0

            # 正方向
            x, y = row + dx, col + dy
            while 0 <= x < n and 0 <= y < n and board[x][y] != opponent:
                space_count += 1
                if board[x][y] == player:
                    own_count += 1
                x += dx
                y += dy

            # 反方向
            x, y = row - dx, col - dy
            while 0 <= x < n and 0 <= y < n and board[x][y] != opponent:
                space_count += 1
                if board[x][y] == player:
                    own_count += 1
                x -= dx
                y -= dy

            if space_count >= 5:
                total += 5 + own_count * 3

        return total
    def order_moves(self, board, candidates, player):
        """
        对候选点排序。
        排序优先级：
        1. 自己能立即赢
        2. 能堵住对手立即赢
        3. 自己局部进攻价值
        4. 对手局部威胁，也就是防守价值
        5. 靠近中心
        """
        scored_moves = []

        opponent = 3 - player

        for move in candidates:
            x, y = move

            # 只允许落在真正空位上
            if board[x][y] != 0:
                continue


            # 1. 如果这步自己能直接赢

            board_attack = board.copy()
            board_attack[x][y] = player

            if self.has_five(board_attack, x, y, player):
                score = self.INF
                scored_moves.append((score, move))
                continue

            # 2. 如果这步能堵住对手立即赢

            board_defense = board.copy()
            board_defense[x][y] = opponent

            if self.has_five(board_defense, x, y, opponent):
                score = self.INF // 2
                scored_moves.append((score, move))
                continue


            # 3. 自己进攻价值
            attack_score = self.local_score(board_attack, x, y, player)


            # 4. 防守价值
            defense_score = self.local_score(board_defense, x, y, opponent)

            # 5. 空间加成
            space_score = self.space_bonus(board, x, y, player)
            opponent_space_score = self.space_bonus(board, x, y, opponent)

            score = attack_score + 1.2 * defense_score + space_score + 0.8 * opponent_space_score

            scored_moves.append((score, move))

        scored_moves.sort(reverse=True, key=lambda item: item[0])

        return [move for score, move in scored_moves]
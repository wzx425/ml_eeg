from enum import Enum, auto
from datetime import datetime, timedelta
from typing import Optional, List
import random


# ============ 1. 定义订单状态枚举（增强版） ============
class OrderStatus(Enum):
    """订单状态枚举"""
    PENDING = auto()  # 待支付
    PAID = auto()  # 已支付
    SHIPPED = auto()  # 已发货
    DELIVERED = auto()  # 已送达
    CANCELLED = auto()  # 已取消
    REFUNDING = auto()  # 退款中
    REFUNDED = auto()  # 已退款

    # 添加辅助方法：判断订单是否可取消
    def can_cancel(self) -> bool:
        """只有待支付和已支付状态可以取消"""
        return self in (OrderStatus.PENDING, OrderStatus.PAID)

    # 添加辅助方法：判断订单是否已完成
    def is_finished(self) -> bool:
        """订单是否已终结（不可再变更）"""
        return self in (OrderStatus.DELIVERED, OrderStatus.CANCELLED, OrderStatus.REFUNDED)

    # 添加辅助方法：获取状态描述
    def description(self) -> str:
        """获取状态的中文描述"""
        descriptions = {
            OrderStatus.PENDING: "待支付",
            OrderStatus.PAID: "已支付，等待发货",
            OrderStatus.SHIPPED: "已发货，运输中",
            OrderStatus.DELIVERED: "已送达，订单完成",
            OrderStatus.CANCELLED: "已取消",
            OrderStatus.REFUNDING: "退款处理中",
            OrderStatus.REFUNDED: "已退款"
        }
        return descriptions.get(self, "未知状态")

    # 获取下一个状态（状态机）
    def next_status(self) -> Optional['OrderStatus']:
        """获取订单的下一个合法状态"""
        transitions = {
            OrderStatus.PENDING: OrderStatus.PAID,
            OrderStatus.PAID: OrderStatus.SHIPPED,
            OrderStatus.SHIPPED: OrderStatus.DELIVERED,
            OrderStatus.REFUNDING: OrderStatus.REFUNDED,
        }
        return transitions.get(self)


# ============ 2. 定义支付方式枚举 ============
class PaymentMethod(Enum):
    """支付方式"""
    ALIPAY = "支付宝"
    WECHAT = "微信支付"
    CREDIT_CARD = "信用卡"
    BANK_TRANSFER = "银行转账"

    def is_online(self) -> bool:
        """是否在线支付"""
        return self in (PaymentMethod.ALIPAY, PaymentMethod.WECHAT)


# ============ 3. 订单类 ============
class Order:
    """订单类"""

    def __init__(self, order_id: str, amount: float, payment_method: PaymentMethod):
        self.order_id = order_id
        self.amount = amount
        self.payment_method = payment_method
        self.status = OrderStatus.PENDING  # 初始状态：待支付
        self.created_at = datetime.now()
        self.updated_at = self.created_at
        self.shipping_address: Optional[str] = None
        self.tracking_number: Optional[str] = None

    def pay(self) -> bool:
        """支付订单"""
        if self.status != OrderStatus.PENDING:
            print(f"❌ 订单 {self.order_id} 当前状态为 {self.status.description()}，无法支付")
            return False

        # 模拟支付成功
        self.status = OrderStatus.PAID
        self.updated_at = datetime.now()
        print(f"✅ 订单 {self.order_id} 支付成功！金额：¥{self.amount}")
        return True

    def ship(self, tracking_number: str) -> bool:
        """发货"""
        if self.status != OrderStatus.PAID:
            print(f"❌ 订单 {self.order_id} 当前状态为 {self.status.description()}，无法发货")
            return False

        self.status = OrderStatus.SHIPPED
        self.tracking_number = tracking_number
        self.updated_at = datetime.now()
        print(f"📦 订单 {self.order_id} 已发货，运单号：{tracking_number}")
        return True

    def deliver(self) -> bool:
        """确认送达"""
        if self.status != OrderStatus.SHIPPED:
            print(f"❌ 订单 {self.order_id} 当前状态为 {self.status.description()}，无法确认送达")
            return False

        self.status = OrderStatus.DELIVERED
        self.updated_at = datetime.now()
        print(f"🎉 订单 {self.order_id} 已送达！")
        return True

    def cancel(self) -> bool:
        """取消订单"""
        if not self.status.can_cancel():
            print(f"❌ 订单 {self.order_id} 当前状态为 {self.status.description()}，无法取消")
            return False

        self.status = OrderStatus.CANCELLED
        self.updated_at = datetime.now()
        print(f"🗑️ 订单 {self.order_id} 已取消")
        return True

    def refund(self) -> bool:
        """申请退款"""
        if self.status not in (OrderStatus.PAID, OrderStatus.SHIPPED):
            print(f"❌ 订单 {self.order_id} 当前状态为 {self.status.description()}，无法退款")
            return False

        self.status = OrderStatus.REFUNDING
        self.updated_at = datetime.now()
        print(f"💰 订单 {self.order_id} 退款申请已提交")
        return True

    def complete_refund(self) -> bool:
        """完成退款"""
        if self.status != OrderStatus.REFUNDING:
            print(f"❌ 订单 {self.order_id} 当前状态为 {self.status.description()}，无法完成退款")
            return False

        self.status = OrderStatus.REFUNDED
        self.updated_at = datetime.now()
        print(f"✅ 订单 {self.order_id} 退款已完成")
        return True

    def get_status_display(self) -> str:
        """获取状态显示信息"""
        return f"订单 {self.order_id}: {self.status.description()} ({self.status.name})"

    def __str__(self):
        return f"<Order {self.order_id} | {self.status.description()} | ¥{self.amount}>"


# ============ 4. 订单管理类 ============
class OrderManager:
    """订单管理器"""

    def __init__(self):
        self.orders: List[Order] = []

    def create_order(self, amount: float, payment_method: PaymentMethod) -> Order:
        """创建订单"""
        order_id = f"ORD{datetime.now().strftime('%Y%m%d%H%M%S')}{random.randint(100, 999)}"
        order = Order(order_id, amount, payment_method)
        self.orders.append(order)
        print(f"🆕 订单创建成功：{order}")
        return order

    def get_orders_by_status(self, status: OrderStatus) -> List[Order]:
        """按状态筛选订单"""
        return [order for order in self.orders if order.status == status]

    def get_order_statistics(self) -> dict:
        """获取订单统计信息"""
        stats = {}
        for status in OrderStatus:
            count = len(self.get_orders_by_status(status))
            if count > 0:
                stats[status.name] = {
                    "count": count,
                    "description": status.description(),
                    "can_cancel": status.can_cancel(),
                    "is_finished": status.is_finished()
                }
        return stats


# ============ 5. 使用示例（完整流程） ============
def main():
    print("=" * 60)
    print("🏪 电商订单管理系统")
    print("=" * 60)

    # 创建订单管理器
    manager = OrderManager()

    # 1. 创建订单
    print("\n📝 1. 创建订单")
    order1 = manager.create_order(299.99, PaymentMethod.ALIPAY)
    order2 = manager.create_order(599.00, PaymentMethod.WECHAT)
    order3 = manager.create_order(99.90, PaymentMethod.CREDIT_CARD)

    # 2. 测试各种操作
    print("\n🔄 2. 测试订单操作流程")

    # 订单1：正常流程（支付→发货→送达）
    print("\n--- 订单1 正常流程 ---")
    order1.pay()
    order1.ship("SF1234567890")
    order1.deliver()

    # 订单2：支付后取消
    print("\n--- 订单2 支付后取消 ---")
    order2.pay()
    order2.cancel()  # 可以取消（PAID状态）

    # 订单3：退款流程
    print("\n--- 订单3 退款流程 ---")
    order3.pay()
    order3.ship("YT9876543210")
    order3.refund()
    order3.complete_refund()

    # 3. 测试非法操作
    print("\n⛔ 3. 测试非法操作（异常流程）")
    order1.pay()  # 已送达，不能再次支付
    order3.ship("YT1234567890")  # 已退款，不能发货

    # 4. 查看订单列表
    print("\n📋 4. 所有订单状态")
    for order in manager.orders:
        print(f"  {order}")

    # 5. 按状态筛选
    print("\n🔍 5. 查询已支付的订单")
    paid_orders = manager.get_orders_by_status(OrderStatus.PAID)
    if paid_orders:
        for order in paid_orders:
            print(f"  {order}")
    else:
        print("  没有已支付的订单")

    # 6. 使用枚举方法
    print("\n📊 6. 枚举方法演示")
    test_status = OrderStatus.PENDING
    print(f"  {test_status.name} 可以取消吗？{test_status.can_cancel()}")
    print(f"  {test_status.name} 是否已终结？{test_status.is_finished()}")
    print(f"  {test_status.name} 的下一个状态：{test_status.next_status()}")

    # 7. 统计信息
    print("\n📊 7. 订单统计")
    stats = manager.get_order_statistics()
    for status_name, info in stats.items():
        print(f"  {info['description']} ({status_name}): {info['count']} 单")
        if info['can_cancel']:
            print(f"    ✅ 可取消")
        if info['is_finished']:
            print(f"    ✅ 已终结")

    # 8. 支付方式判断
    print("\n💳 8. 支付方式判断")
    for order in manager.orders:
        is_online = order.payment_method.is_online()
        print(f"  {order.order_id}: {order.payment_method.value} {'✅ 在线支付' if is_online else '❌ 线下支付'}")

    # 9. 遍历所有状态（演示）
    print("\n📖 9. 所有订单状态列表")
    for status in OrderStatus:
        print(f"  {status.name:15} -> {status.description()}")


# ============ 6. 额外高级用法：在条件判断中直接使用枚举 ============
def process_order(order: Order):
    """基于枚举的状态机处理（替代 if-else 的优雅方式）"""
    # 方式1：直接比较
    if order.status == OrderStatus.PENDING:
        print(f"⏳ 订单 {order.order_id} 等待支付")

    # 方式2：使用枚举方法
    elif order.status.can_cancel():
        print(f"🔄 订单 {order.order_id} 可以取消")

    # 方式3：使用 description()
    else:
        print(f"📌 订单 {order.order_id} 当前状态：{order.status.description()}")


if __name__ == "__main__":
    main()

    # 额外演示：process_order 函数
    print("\n" + "=" * 60)
    print("🔧 额外演示：process_order 函数")
    print("=" * 60)
    test_order = Order("TEST001", 100.00, PaymentMethod.ALIPAY)
    process_order(test_order)
    test_order.pay()
    process_order(test_order)
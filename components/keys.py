# 上下游插件约定、业务流程依赖的内部变量，变更要评估兼容性

# 注意区分：
#   流水线op函数return的数据，是pipeline节点间衔接的参数
#   内部依赖信息是op节点的入参之外，还要依赖上游op的非出参信息

# 如crop插件裁剪之后只能返回图像，出参要满足后续衔接的图像检测节点入参
# 而后续节点需要恢复裁剪图像到原始图像上，需要依赖crop边界等相关信息

# 若op函数的出入参都使用dict的形式，可以完全覆盖以上内外依赖的信息，
# 但不受控制的灵活性，可维护和可读性骤然上升，扁平直白的参数更友好。

# pipeline内部相互依赖的缓存数据的key定义
CROP_BBOX_REGIONS = "crop_bbox_regions"  # 目标检查裁剪子图的region信息
CROP_SEG_REGIONS = "crop_seg_regions"  # 图像分割裁剪子图的region信息

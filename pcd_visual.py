import open3d as o3d

def save_pcd_as_png(pcd_file, png_file):
    # 1. 读取点云
    pcd = o3d.io.read_point_cloud(pcd_file)
    if pcd.is_empty():
        print("读取失败或文件为空！")
        return

    # 2. 创建可视化器
    vis = o3d.visualization.Visualizer()
    
    # visible=False 表示在后台渲染，不弹出窗口
    vis.create_window(window_name="Capture", width=800, height=600, visible=False)
    
    # 3. 将点云添加到可视化器中
    vis.add_geometry(pcd)
    
    # 可选：你可以获取相机的控制参数来调整视角
    # view_control = vis.get_view_control()
    # view_control.set_front([0, 0, -1]) 
    
    # 4. 更新渲染并截图保存
    vis.poll_events()
    vis.update_renderer()
    vis.capture_screen_image(png_file)
    
    # 5. 销毁窗口，释放资源
    vis.destroy_window()
    print(f"图像已成功保存至: {png_file}")

if __name__ == "__main__":
    # 替换为你的文件路径
    input_pcd = "/vepfs-mlp2/c20250505/240906016/jjy/WoTE/dataset/sensor_blobs/trainval/2021.05.12.19.36.12_veh-35_00005_00204/MergedPointCloud/0a678d2136b35b56.pcd"
    output_png = "output_image.png"
    
    save_pcd_as_png(input_pcd, output_png)